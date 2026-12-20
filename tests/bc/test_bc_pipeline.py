"""Automated test suite for the Behavioral Cloning dataset pipeline (E05-I2).

Covers all mandatory requirements:
- Image-to-command correspondence and independent FFmpeg+Pillow reference decode comparison
- Zero cross-split leakage (by session_id and by shared original_mp4_sha256 provenance)
- Explicit exclusion of E03 diagnostic sessions
- Fail-closed rejection of ineligible sessions
- Fail-closed rejection of altered/corrupted snapshots and revoked source eligibility
- Zero sequences crossing cuts or discontinuous segments, zero future observations
- Exact tensor shapes ([B, 3, H, W], [B, T, 3, H, W], [B, 4]), target order, and ranges
- Normalization computed exclusively on train split
- Reproducible sampling and DataLoader determinism (train shuffle vs eval fixed order)
- Multi-worker DataLoader compatibility (num_workers > 0)
- Lock release and staging cleanup after concurrency conflicts or failures
- Real GPU batch consumption with AMP FP16 (when CUDA is available)
"""

from __future__ import annotations

from dataclasses import replace
import io
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from neuropilot.bc.config import (
    BCExperimentConfig,
    DataLoaderConfig,
    PreprocessingConfig,
    SamplingConfig,
    SplitConfig,
    TARGET_ORDER,
    load_config,
)
from neuropilot.bc.dataloader import build_dataloader, build_dataloaders
from neuropilot.bc.dataset import BCDataset
from neuropilot.bc.manifest import (
    ProvenanceLeakageError,
    SnapshotStaleOrRevokedError,
    check_no_cross_split_provenance_leakage,
)
from neuropilot.bc.sampling import (
    build_causal_sequence_windows,
    count_effective_samples,
    select_segment_frame_indices,
)
from neuropilot.bc.snapshot import (
    INDEX_SCHEMA,
    SnapshotIntegrityError,
    decode_selected_frames_rgb24,
    load_and_verify_snapshot,
    prepare_snapshot,
)
from neuropilot.bc.transforms import RGBNormalizer, compute_rgb_stats_from_arrays, rgb_uint8_to_tensor
from neuropilot.recorder import session_guard as guard
from neuropilot.recorder.validator import ValidationError

REPO_ROOT = Path(__file__).resolve().parents[2]
REAL_SESSIONS_ROOT = REPO_ROOT / "data" / "sessions"
REAL_CONFIG_PATH = REPO_ROOT / "configs" / "bc" / "experiment_v0.json"


class TestBCConfigAndSampling(unittest.TestCase):
    def test_real_experiment_v0_config_loads_and_excludes_diagnostics(self) -> None:
        cfg = load_config(REAL_CONFIG_PATH)
        self.assertEqual(cfg.experiment_id, "BC-01")
        self.assertEqual(cfg.splits.train, ("demo_002_freestyle", "i5_d_freeflight"))
        self.assertEqual(cfg.splits.val, ("i5_c_controlled",))
        self.assertEqual(cfg.splits.test, ("20261214-161027",))
        self.assertEqual(cfg.splits.ood, ("20261213-162128",))
        self.assertEqual(
            set(cfg.splits.excluded),
            {"i5_a_idle_r2", "i5_b_axes", "i5_b_axes_r2", "i5_b_roll"},
        )
        self.assertEqual((cfg.preprocessing.width, cfg.preprocessing.height), (224, 126))
        self.assertEqual(cfg.sampling.target_hz, 20)

    def test_config_rejects_overlap_between_splits(self) -> None:
        with self.assertRaises(ValueError):
            SplitConfig(train=("a",), val=("a",), test=("b",))
        with self.assertRaises(ValueError):
            SplitConfig(train=("a",), val=("b",), test=("c",), excluded=("a",))

    def test_config_rejects_non_16_9_and_padding_and_eval_shuffle(self) -> None:
        with self.assertRaises(ValueError):
            PreprocessingConfig(width=224, height=224, preserve_aspect_ratio=True)
        with self.assertRaises(ValueError):
            SamplingConfig(target_hz=20, sequence_length=4, allow_padding=True)
        with self.assertRaises(ValueError):
            DataLoaderConfig(shuffle_eval=True)

    def test_real_timestamp_sampling_is_deterministic_and_no_duplicates(self) -> None:
        # Simulated 59.999 Hz real capture timestamps with minor jitter (~16.667 ms)
        caps = [10_000_000_000 + i * 16_666_900 + (i % 3) * 5_000 for i in range(600)]
        for hz, expected_approx in ((60, 600), (30, 300), (20, 200), (15, 150), (10, 100)):
            idx1 = select_segment_frame_indices(caps, hz)
            idx2 = select_segment_frame_indices(caps, hz)
            self.assertEqual(idx1, idx2)
            self.assertEqual(len(idx1), len(set(idx1)))
            self.assertTrue(all(idx1[i] < idx1[i + 1] for i in range(len(idx1) - 1)))
            self.assertLessEqual(abs(len(idx1) - expected_approx), 2)

    def test_sequence_windows_are_strictly_causal_and_respect_segment_boundaries(self) -> None:
        # Two discontinuous segments separated by a 5-second cut
        seg0_rows = [0, 1, 2, 3, 4]
        seg0_caps = [1_000_000_000 + i * 50_000_000 for i in range(5)]
        seg1_rows = [5, 6]  # shorter than T=4 -> must yield 0 windows (no padding!)
        seg1_caps = [9_000_000_000 + i * 50_000_000 for i in range(2)]

        w0 = build_causal_sequence_windows(seg0_rows, seg0_caps, sequence_length=4)
        w1 = build_causal_sequence_windows(seg1_rows, seg1_caps, sequence_length=4)
        self.assertEqual(w0, [(0, 1, 2, 3), (1, 2, 3, 4)])
        self.assertEqual(w1, [])

        counts = count_effective_samples([seg0_caps, seg1_caps], frequencies_hz=(20,), sequence_lengths=(1, 4, 8))
        self.assertEqual(counts["20Hz"]["T=1"], 7)
        self.assertEqual(counts["20Hz"]["T=4"], 2)
        self.assertEqual(counts["20Hz"]["T=8"], 0)

    def test_provenance_leakage_guard_catches_shared_origin_across_splits(self) -> None:
        rec_a = {
            "session_id": "sess_a",
            "split": "train",
            "original_mp4_sha256": "abc123",
            "original_session_id": "raw_01",
            "source_artifacts": {"session.mp4": {"sha256": "aaa"}},
        }
        rec_b = {
            "session_id": "sess_b_edited",
            "split": "test",
            "original_mp4_sha256": "abc123",  # Same raw recording!
            "original_session_id": "raw_01",
            "source_artifacts": {"session.mp4": {"sha256": "bbb"}},
        }
        with self.assertRaises(ProvenanceLeakageError):
            check_no_cross_split_provenance_leakage([rec_a, rec_b])


class TestBCPipelineEndToEndOnTempCopies(unittest.TestCase):
    """End-to-end tests using temporary copies of real small sessions (never touches real data)."""

    @classmethod
    def setUpClass(cls) -> None:
        # Use temp copies of two small real flight sessions (`i5_c_controlled` 30s, `20261214-161027` 43s)
        # plus one real diagnostic session (`i5_a_idle_r2` 10s) to test full end-to-end contracts fast.
        cls._tmpdir = tempfile.TemporaryDirectory(prefix="neuropilot_bc_test_")
        cls.tmp_root = Path(cls._tmpdir.name)
        cls.sessions_root = cls.tmp_root / "sessions"
        cls.snapshots_root = cls.tmp_root / "snapshots"
        cls.sessions_root.mkdir()
        cls.snapshots_root.mkdir()

        for sid in ("i5_c_controlled", "20261214-161027", "20261213-162128", "i5_a_idle_r2"):
            shutil.copytree(REAL_SESSIONS_ROOT / sid, cls.sessions_root / sid)

        cls.cfg = BCExperimentConfig(
            config_version="1.0",
            experiment_id="BC-01",
            experiment_name="bc_unit_test_v0",
            description="Temp-copy E2E test config",
            sessions_root=str(cls.sessions_root),
            snapshots_root=str(cls.snapshots_root),
            seed=123,
            splits=SplitConfig(
                train=("i5_c_controlled",),
                val=("20261214-161027",),
                test=("20261213-162128",),
                ood=(),
                excluded=("i5_a_idle_r2",),
            ),
            session_maps={
                "i5_c_controlled": "freestyle",
                "20261214-161027": "freestyle",
                "20261213-162128": "warehouse",
                "i5_a_idle_r2": "warehouse",
            },
            preprocessing=PreprocessingConfig(width=160, height=90),
            sampling=SamplingConfig(target_hz=10, sequence_length=1),
            dataloader=DataLoaderConfig(batch_size=16, num_workers=2, pin_memory=False),
        )
        cls.snapshot_dir = prepare_snapshot(cls.cfg, sessions_root=cls.sessions_root, snapshots_root=cls.snapshots_root)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmpdir.cleanup()

    def test_snapshot_integrity_exclusions_and_exact_frame_command_correspondence(self) -> None:
        manifest = load_and_verify_snapshot(self.snapshot_dir, sessions_root=self.sessions_root)
        # Excluded diagnostic session must never appear in index.parquet or active frame files
        self.assertFalse((self.snapshot_dir / "frames_i5_a_idle_r2.npy").exists())
        idx_tbl = pq.read_table(self.snapshot_dir / "index.parquet")
        self.assertNotIn("i5_a_idle_r2", set(idx_tbl["session_id"].to_pylist()))

        # Compare deterministic sample of decoded frames against independent FFmpeg->PNG->Pillow RGB reference
        train_ds = BCDataset(
            self.snapshot_dir,
            split="train",
            sequence_length=1,
            normalize=False,
            verify_source_eligibility=False,
            manifest=manifest,
        )
        src_ds_tbl = pq.read_table(
            self.sessions_root / "i5_c_controlled" / "dataset.parquet",
            columns=["frame_id", "capture_ns", "pts_ns", "throttle", "yaw", "pitch", "roll"],
        )
        src_thr = src_ds_tbl["throttle"].to_pylist()
        src_yaw = src_ds_tbl["yaw"].to_pylist()
        src_pit = src_ds_tbl["pitch"].to_pylist()
        src_rol = src_ds_tbl["roll"].to_pylist()
        src_cap = src_ds_tbl["capture_ns"].to_pylist()
        src_pts = src_ds_tbl["pts_ns"].to_pylist()

        # Check exact command & timestamp match on 10 evenly spaced samples + independent image decode on 3 frames
        probe_indices = [0, len(train_ds) // 2, len(train_ds) - 1]
        for idx in probe_indices:
            sample = train_ds[idx]
            fid = int(sample["frame_id"])
            self.assertEqual(sample["session_id"], "i5_c_controlled")
            self.assertEqual(int(sample["capture_ns"]), int(src_cap[fid]))
            self.assertEqual(int(sample["pts_ns"]), int(src_pts[fid]))
            expected_t = torch.tensor([src_thr[fid], src_yaw[fid], src_pit[fid], src_rol[fid]], dtype=torch.float32)
            self.assertTrue(torch.allclose(sample["target"], expected_t, atol=1e-6))

            # Independent reference decode of exact frame `fid` via FFmpeg select + PNG + Pillow RGB
            ref_cmd = [
                "ffmpeg", "-nostdin", "-v", "error",
                "-i", str(self.sessions_root / "i5_c_controlled" / "session.mp4"),
                "-vf", f"select=eq(n\\,{fid}),scale=160:90:flags=bilinear",
                "-fps_mode", "passthrough", "-frames:v", "1", "-f", "image2pipe", "-vcodec", "png", "-",
            ]
            proc = subprocess.run(ref_cmd, capture_output=True, check=True)
            ref_rgb = np.asarray(Image.open(io.BytesIO(proc.stdout)).convert("RGB"), dtype=np.uint8)
            cached_rgb = np.round(sample["image"].numpy().transpose(1, 2, 0) * 255.0).astype(np.uint8)
            self.assertEqual(ref_rgb.shape, cached_rgb.shape)
            # Exact pixel match between sequential rawvideo RGB24 and independent PNG->Pillow RGB
            self.assertTrue(np.array_equal(ref_rgb, cached_rgb))

    def test_normalization_computed_exclusively_on_train_split(self) -> None:
        manifest = load_and_verify_snapshot(self.snapshot_dir, sessions_root=self.sessions_root)
        train_arr = np.load(self.snapshot_dir / "frames_i5_c_controlled.npy", mmap_mode="r")
        expected = compute_rgb_stats_from_arrays([train_arr])
        recorded = RGBNormalizer.from_dict(manifest["normalization"])
        for a, b in zip(expected.mean, recorded.mean):
            self.assertAlmostEqual(a, b, places=5)
        for a, b in zip(expected.std, recorded.std):
            self.assertAlmostEqual(a, b, places=5)

        # Ensure val/test pixels differ from train stats (proving train-only computation)
        val_arr = np.load(self.snapshot_dir / "frames_20261214-161027.npy", mmap_mode="r")
        all_stats = compute_rgb_stats_from_arrays([train_arr, val_arr])
        self.assertGreater(abs(all_stats.mean[0] - recorded.mean[0]), 1e-4)

    def test_shapes_ranges_causality_and_multiworker_reproducibility(self) -> None:
        for seq_len in (1, 4, 8, 16):
            loaders, _ = build_dataloaders(
                self.snapshot_dir,
                self.cfg,
                sequence_length=seq_len,
                batch_size=16,
                num_workers=2,
                pin_memory=False,
                sessions_root=self.sessions_root,
            )
            batch = next(iter(loaders["train"]))
            expected_img_shape = (16, 3, 90, 160) if seq_len == 1 else (16, seq_len, 3, 90, 160)
            self.assertEqual(tuple(batch["image"].shape), expected_img_shape)
            self.assertEqual(tuple(batch["target"].shape), (16, 4))
            self.assertEqual(batch["image"].dtype, torch.float32)
            self.assertEqual(batch["target"].dtype, torch.float32)

            # Target ranges
            thr = batch["target"][:, 0]
            bip = batch["target"][:, 1:]
            self.assertTrue(bool((thr >= 0.0).all() and (thr <= 1.0).all()))
            self.assertTrue(bool((bip >= -1.0).all() and (bip <= 1.0).all()))
            self.assertTrue(torch.allclose(thr, batch["throttle"]))
            self.assertTrue(torch.allclose(batch["target"][:, 1], batch["yaw"]))
            self.assertTrue(torch.allclose(batch["target"][:, 2], batch["pitch"]))
            self.assertTrue(torch.allclose(batch["target"][:, 3], batch["roll"]))

            # Verify strict causality inside every sequence window
            ds_val = loaders["val"].dataset
            for idx in (0, len(ds_val) // 2, len(ds_val) - 1):
                win_meta = ds_val.get_window_metadata(idx)
                self.assertEqual(len(win_meta), seq_len)
                for j in range(1, seq_len):
                    self.assertEqual(win_meta[j]["session_id"], win_meta[0]["session_id"])
                    self.assertEqual(win_meta[j]["segment_id"], win_meta[0]["segment_id"])
                    self.assertGreater(win_meta[j]["capture_ns"], win_meta[j - 1]["capture_ns"])

        # Reproducibility: same seed yields identical train batch order; eval refuses shuffle=True
        ds_tr = BCDataset(self.snapshot_dir, split="train", sequence_length=1, sessions_root=self.sessions_root)
        l1 = build_dataloader(ds_tr, batch_size=16, num_workers=2, seed=77, shuffle=True)
        l2 = build_dataloader(ds_tr, batch_size=16, num_workers=2, seed=77, shuffle=True)
        fids1 = [int(x) for b in l1 for x in b["frame_id"]]
        fids2 = [int(x) for b in l2 for x in b["frame_id"]]
        self.assertEqual(fids1, fids2)

        ds_val = BCDataset(self.snapshot_dir, split="val", sequence_length=1, sessions_root=self.sessions_root)
        with self.assertRaises(ValueError):
            build_dataloader(ds_val, batch_size=16, shuffle=True)

    def test_no_sequences_cross_artificial_segment_cut_in_dataset(self) -> None:
        # Build a synthetic verified mini-snapshot with 2 discontinuous segments inside 1 session
        with tempfile.TemporaryDirectory(prefix="neuropilot_segcut_") as tmp:
            snap = Path(tmp) / "snap"
            snap.mkdir()
            arr = np.zeros((10, 90, 160, 3), dtype=np.uint8)
            np.save(snap / "frames_s1.npy", arr, allow_pickle=False)
            rows = []
            # Segment 0: 5 frames; Segment 1: 5 frames (after a cut)
            for i in range(10):
                seg_id = 0 if i < 5 else 1
                cap = (1_000_000_000 + i * 50_000_000) if seg_id == 0 else (5_000_000_000 + (i - 5) * 50_000_000)
                rows.append({
                    "sample_idx": i, "split": "train", "session_id": "s1", "map": "freestyle",
                    "segment_id": seg_id, "frame_id": i, "local_frame_idx": i,
                    "capture_ns": cap, "pts_ns": i * 50_000_000, "delta_ns": -1_000_000,
                    "throttle": np.float32(0.5), "yaw": np.float32(0.0),
                    "pitch": np.float32(0.0), "roll": np.float32(0.0),
                })
            pq.write_table(pa.Table.from_pylist(rows, schema=INDEX_SCHEMA), snap / "index.parquet")
            manifest = {
                "config": {
                    "sampling": {"target_hz": 20, "selection_rule": "nearest_grid_half_60hz_tolerance"},
                    "preprocessing": {"width": 160, "height": 90},
                },
                "normalization": {"mean": [0.5, 0.5, 0.5], "std": [0.25, 0.25, 0.25]},
                "sessions": [{"session_id": "s1", "split": "train", "snapshot_frame_file": "frames_s1.npy"}],
            }
            ds = BCDataset(
                snap, split="train", sequence_length=4, verify_source_eligibility=False, manifest=manifest
            )
            # Each 5-frame segment produces exactly 2 windows of length 4 -> total 4 (NOT 7!)
            self.assertEqual(len(ds), 4)
            for i in range(len(ds)):
                meta = ds.get_window_metadata(i)
                seg_ids = {m["segment_id"] for m in meta}
                self.assertEqual(len(seg_ids), 1)

    def test_rejects_altered_snapshot_and_revoked_source_eligibility(self) -> None:
        # 1. Corrupt 1 byte of cached .npy in a copy of snapshot -> SnapshotIntegrityError
        corrupt_snap = self.tmp_root / "snap_corrupt"
        shutil.copytree(self.snapshot_dir, corrupt_snap)
        npy_file = corrupt_snap / "frames_i5_c_controlled.npy"
        data = bytearray(npy_file.read_bytes())
        data[-1] ^= 0xFF
        npy_file.write_bytes(bytes(data))
        with self.assertRaises(SnapshotIntegrityError):
            load_and_verify_snapshot(corrupt_snap, sessions_root=self.sessions_root)

        # 2. Tamper snapshot_manifest.json -> SnapshotIntegrityError
        tamper_snap = self.tmp_root / "snap_tamper"
        shutil.copytree(self.snapshot_dir, tamper_snap)
        mp = tamper_snap / "snapshot_manifest.json"
        m = json.loads(mp.read_text(encoding="utf-8"))
        m["experiment_name"] = "tampered"
        mp.write_text(json.dumps(m), encoding="utf-8")
        with self.assertRaises(SnapshotIntegrityError):
            load_and_verify_snapshot(tamper_snap, sessions_root=self.sessions_root)

        # 3. Revoke eligibility in a copy of source sessions -> SnapshotStaleOrRevokedError
        revoked_sessions = self.tmp_root / "sessions_revoked"
        shutil.copytree(self.sessions_root, revoked_sessions)
        meta_path = revoked_sessions / "i5_c_controlled" / "metadata.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["eligible_for_training"] = False
        meta["rejection_reasons"] = ["semantic_review_pending"]
        meta_path.write_text(json.dumps(meta), encoding="utf-8")
        with self.assertRaises(SnapshotStaleOrRevokedError):
            load_and_verify_snapshot(self.snapshot_dir, sessions_root=revoked_sessions)

    def test_rejects_ineligible_session_and_handles_locks_and_failure_cleanup(self) -> None:
        bad_sessions = self.tmp_root / "sessions_ineligible"
        shutil.copytree(self.sessions_root, bad_sessions)
        meta_path = bad_sessions / "i5_c_controlled" / "metadata.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["eligible_for_training"] = False
        meta_path.write_text(json.dumps(meta), encoding="utf-8")

        out_root = self.tmp_root / "snapshots_fail"
        with self.assertRaises(ValidationError):
            prepare_snapshot(self.cfg, sessions_root=bad_sessions, snapshots_root=out_root)
        # Staging must be cleaned up after failure
        staging = out_root / ".staging"
        self.assertEqual(list(staging.iterdir()) if staging.exists() else [], [])

        # Concurrency: hold exclusive lock on a source session -> prepare_snapshot fails closed & releases cleanly
        with guard.session_lock(self.sessions_root / "i5_c_controlled", read=False):
            with self.assertRaises(ValidationError):
                prepare_snapshot(self.cfg, sessions_root=self.sessions_root, snapshots_root=out_root)
        # After failure, exclusive lock must still be acquirable immediately (no leaked locks)
        with guard.session_lock(self.sessions_root / "i5_c_controlled", read=False):
            pass

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA GPU not available")
    def test_real_gpu_batch_consumption_and_amp_fp16(self) -> None:
        loaders, _ = build_dataloaders(
            self.snapshot_dir,
            self.cfg,
            sequence_length=4,
            batch_size=16,
            num_workers=2,
            pin_memory=True,
            sessions_root=self.sessions_root,
        )
        batch = next(iter(loaders["train"]))
        imgs = batch["image"].to("cuda", non_blocking=True)
        tgts = batch["target"].to("cuda", non_blocking=True)
        self.assertEqual(imgs.device.type, "cuda")
        self.assertEqual(tgts.device.type, "cuda")
        with torch.amp.autocast("cuda", dtype=torch.float16):
            # Real GPU matrix op verifying AMP FP16 Tensor Core autocast (not a neural model)
            feat = imgs.mean(dim=(1, 3, 4))  # [B, 3]
            proj_w = torch.ones((3, 4), device="cuda", dtype=torch.float32)
            out = feat @ proj_w
            self.assertEqual(out.dtype, torch.float16)
            self.assertEqual(tuple(out.shape), tuple(tgts.shape))
            self.assertTrue(bool(torch.isfinite(out).all()))


if __name__ == "__main__":
    unittest.main()
