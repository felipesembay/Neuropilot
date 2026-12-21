"""Controlled runtime (Test B), controlled failures (Test E), causality, metrics, annotations, and zero-actuation proofs for E06-I2 Shadow Mode."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest

import numpy as np
import pyarrow.parquet as pq

from neuropilot.pilot.capture import MockHumanControlReader, ReplayFrameSource
from neuropilot.pilot.config import REPO_ROOT, ShadowRuntimeConfig
from neuropilot.pilot.contracts import ANNOTATION_CATEGORIES, HumanActionSample
from neuropilot.pilot.session import (
    ShadowSessionConflictError,
    ShadowSessionLock,
    add_shadow_annotation,
    delete_shadow_annotation,
    discover_shadow_sessions,
    load_shadow_annotations,
    load_shadow_samples,
    load_shadow_session_detail,
)
from neuropilot.pilot.shadow import ShadowModeRunner
from tests.pilot.test_inference_engine import _save_synthetic_checkpoint


def _make_frames(n: int = 24) -> list[np.ndarray]:
    rng = np.random.default_rng(42)
    return [rng.integers(0, 256, size=(126, 224, 3), dtype=np.uint8) for _ in range(n)]


class TestShadowModeRuntimeAndFailures(unittest.TestCase):
    def test_zero_actuation_static_code_audit(self) -> None:
        """Prove that no module in `src/neuropilot/pilot/` or `pilot_api.py` imports UInput,
        virtual_controller, or writes to `/dev/uinput`."""
        pilot_files = list((REPO_ROOT / "src" / "neuropilot" / "pilot").glob("*.py"))
        pilot_files.append(REPO_ROOT / "src" / "neuropilot" / "explorer" / "pilot_api.py")
        pilot_files.append(REPO_ROOT / "scripts" / "run_shadow.py")

        forbidden_tokens = ("virtual_controller", "UInput", "/dev/uinput", "EVIOCGRAB")
        for path in pilot_files:
            src = path.read_text(encoding="utf-8")
            tree = ast.parse(src, filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        for bad in forbidden_tokens:
                            self.assertNotIn(bad, alias.name, f"Forbidden import in {path}")
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    for bad in forbidden_tokens:
                        self.assertNotIn(bad, mod, f"Forbidden import-from in {path}")
                    for alias in node.names:
                        for bad in forbidden_tokens:
                            self.assertNotIn(bad, alias.name, f"Forbidden imported name in {path}")
            # Also verify no string literal opens /dev/uinput
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "open":
                    for arg in node.args:
                        if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                            self.assertNotIn("uinput", arg.value)

    def test_controlled_shadow_run_persistence_metrics_and_annotations(self) -> None:
        """Test B (isolated): full Shadow Mode session, causal + operational metrics, int64 timestamps, and manual annotations."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            models_root = root / "models"
            sessions_root = root / "shadow_sessions"
            ckpt = _save_synthetic_checkpoint(models_root, "bc01_v5b_synth", action_representation="normalized_tanh")

            frames = _make_frames(30)
            src = ReplayFrameSource(frames, target_hz=40.0, paced=True, queue_maxsize=2)
            ctrl = MockHumanControlReader(
                action_fn=lambda i: (
                    0.5 + 0.35 * np.sin(i * 0.15),
                    0.3 * np.cos(i * 0.12),
                    0.2 * np.sin(i * 0.1),
                    -0.2 * np.cos(i * 0.08),
                ),
                sample_hz=120.0,
            )
            cfg = ShadowRuntimeConfig(
                mode="shadow_only",
                actuation_enabled=False,
                device="cpu",
                precision="fp32",
                target_hz=20,
                warmup_iterations=2,
                record_video=False,
                ui_preview_hz=5.0,
            )
            runner = ShadowModeRunner(
                config=cfg,
                checkpoint_id_or_path=ckpt,
                session_id="shadow_test_b_01",
                duration_s=5.0,
                frame_source=src,
                controller_reader=ctrl,
                sessions_root=sessions_root,
                models_root=models_root,
                experiments_root=root / "experiments",
            )
            report = runner.run()
            self.assertEqual(report["simulator_commands_sent"], 0)
            self.assertEqual(report["causality_violations_in_parquet"], 0)
            self.assertGreater(report["predictions_valid_rows"], 10)
            self.assertEqual(report["stop_reason"], "source_eof")

            sdir = sessions_root / "shadow_test_b_01"
            for expected in (
                "metadata.json",
                "frames.parquet",
                "human_actions.parquet",
                "predictions.parquet",
                "telemetry.parquet",
                "annotations.jsonl",
                "quality_report.json",
                "shadow.log",
            ):
                self.assertTrue((sdir / expected).is_file(), f"Missing artifact: {expected}")

            # Verify int64 timestamps & causal invariant in Parquet
            pred_tbl = pq.read_table(sdir / "predictions.parquet")
            self.assertEqual(str(pred_tbl.schema.field("capture_timestamp_ns").type), "int64")
            for row in pred_tbl.to_pylist():
                if row["causal_valid"]:
                    self.assertLessEqual(row["human_causal_timestamp_ns"], row["capture_timestamp_ns"])
                    self.assertLessEqual(row["human_causal_delta_ns"], 0)

            # Verify dual behavioral metrics computed
            bm = report["behavioral_metrics"]
            self.assertTrue(bm["causal_capture_aligned"]["available"])
            self.assertTrue(bm["operational_prediction_available"]["available"])
            self.assertEqual(bm["metrics_version"], "2.0")

            # Verify discovery, detail, stringified int64 samples, and annotations CRUD
            listed = discover_shadow_sessions(sessions_root)
            self.assertEqual(len(listed), 1)
            self.assertEqual(listed[0]["session_id"], "shadow_test_b_01")

            samples = load_shadow_samples(sessions_root, "shadow_test_b_01")
            assert samples is not None
            self.assertIsInstance(samples["samples"][0]["capture_timestamp_ns"], str)

            ann = add_shadow_annotation(
                sdir,
                category=ANNOTATION_CATEGORIES[0],
                start_s=0.2,
                end_s=0.6,
                note="Decolagem inicial controlada",
            )
            self.assertIsInstance(ann["start_ns"], str)
            loaded_anns = load_shadow_annotations(sdir)
            self.assertEqual(len(loaded_anns), 1)
            self.assertTrue(delete_shadow_annotation(sdir, ann["annotation_id"]))
            self.assertEqual(len(load_shadow_annotations(sdir)), 0)
            detail = load_shadow_session_detail(sessions_root, "shadow_test_b_01")
            self.assertIsNotNone(detail)

    def test_strict_causality_never_reads_future_human_action(self) -> None:
        ctrl = MockHumanControlReader()
        ctrl.push_sample(
            HumanActionSample(
                action_id=1,
                timestamp_ns=1_000_000_000,
                received_ns=1_000_000_100,
                throttle=0.4,
                yaw=0.0,
                pitch=0.0,
                roll=0.0,
            )
        )
        ctrl.push_sample(
            HumanActionSample(
                action_id=2,
                timestamp_ns=2_000_000_000,
                received_ns=2_000_000_100,
                throttle=0.9,
                yaw=0.5,
                pitch=0.0,
                roll=0.0,
            )
        )
        c1 = ctrl.latest_causal_action(1_500_000_000)
        assert c1 is not None
        self.assertEqual(c1.action_id, 1)
        self.assertAlmostEqual(c1.throttle or 0.0, 0.4)
        self.assertIsNone(ctrl.latest_causal_action(500_000_000))

    def test_stale_frames_marked_invalid(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            models_root = root / "models"
            sessions_root = root / "shadow_sessions"
            ckpt = _save_synthetic_checkpoint(models_root, "bc01_stale")
            # Inject 300ms stale capture timestamps (> 150ms threshold)
            src = ReplayFrameSource(_make_frames(6), target_hz=50.0, paced=False, stale_offset_ns=300_000_000)
            ctrl = MockHumanControlReader()
            cfg = ShadowRuntimeConfig(
                device="cpu", warmup_iterations=1, record_video=False, stale_frame_threshold_ms=150.0
            )
            runner = ShadowModeRunner(
                config=cfg,
                checkpoint_id_or_path=ckpt,
                session_id="shadow_stale_test",
                frame_source=src,
                controller_reader=ctrl,
                sessions_root=sessions_root,
                models_root=models_root,
                experiments_root=root / "exp",
            )
            report = runner.run()
            self.assertEqual(report["predictions_valid_rows"], 0)
            self.assertGreater(report["telemetry"]["stale_frames"], 0)

    def test_e_controlled_failures_capture_loss_disconnect_interrupt_and_persistence(self) -> None:
        """Test E: capture loss, controller disconnect, user stop interrupt, queue pressure, and persistence failure."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            models_root = root / "models"
            sessions_root = root / "shadow_sessions"
            ckpt = _save_synthetic_checkpoint(models_root, "bc01_fail_tests")
            cfg = ShadowRuntimeConfig(device="cpu", warmup_iterations=1, record_video=False)

            # E1: Capture loss
            src_loss = ReplayFrameSource(_make_frames(20), target_hz=60.0, paced=True, stall_after_n=5)
            rep_loss = ShadowModeRunner(
                config=cfg,
                checkpoint_id_or_path=ckpt,
                session_id="shadow_e_capture_loss",
                frame_source=src_loss,
                controller_reader=MockHumanControlReader(),
                sessions_root=sessions_root,
                models_root=models_root,
                experiments_root=root / "exp",
            ).run()
            self.assertEqual(rep_loss["stop_reason"], "capture_loss")
            self.assertIn("simulated_capture_loss", rep_loss["failures"])

            # E2: Controller disconnect
            ctrl_disc = MockHumanControlReader(disconnect_after_s=0.05)
            rep_disc = ShadowModeRunner(
                config=cfg,
                checkpoint_id_or_path=ckpt,
                session_id="shadow_e_ctrl_disconnect",
                frame_source=ReplayFrameSource(_make_frames(15), target_hz=30.0, paced=True),
                controller_reader=ctrl_disc,
                sessions_root=sessions_root,
                models_root=models_root,
                experiments_root=root / "exp",
            ).run()
            self.assertEqual(rep_disc["stop_reason"], "controller_disconnected")
            self.assertTrue(any("simulated_controller_disconnect" in f for f in rep_disc["failures"]))

            # E3: User / signal interrupt
            runner_int = ShadowModeRunner(
                config=cfg,
                checkpoint_id_or_path=ckpt,
                session_id="shadow_e_interrupt",
                duration_s=30.0,
                frame_source=ReplayFrameSource(_make_frames(4), target_hz=30.0, paced=True, loop=True),
                controller_reader=MockHumanControlReader(),
                sessions_root=sessions_root,
                models_root=models_root,
                experiments_root=root / "exp",
            )
            t = threading.Timer(0.25, lambda: runner_int.request_stop("signal_sigint"))
            t.start()
            try:
                rep_int = runner_int.run()
            finally:
                t.cancel()
            self.assertEqual(rep_int["stop_reason"], "signal_sigint")

            # E4: Bounded capture queue drop-oldest under burst pressure
            src_burst = ReplayFrameSource(_make_frames(30), target_hz=500.0, paced=False, queue_maxsize=2)
            src_burst.start()
            time.sleep(0.15)
            st_burst = src_burst.status()
            src_burst.stop()
            self.assertLessEqual(st_burst["queue_size"], 2)
            self.assertGreater(st_burst["dropped_frames"], 0)

            # E5: Persistence failure detected and stops cleanly
            def _boom(_stream, _rows):
                raise OSError("simulated_disk_full")

            rep_io = ShadowModeRunner(
                config=cfg,
                checkpoint_id_or_path=ckpt,
                session_id="shadow_e_persistence_fail",
                frame_source=ReplayFrameSource(_make_frames(60), target_hz=60.0, paced=True),
                controller_reader=MockHumanControlReader(),
                sessions_root=sessions_root,
                models_root=models_root,
                experiments_root=root / "exp",
                writer_hook=_boom,
            ).run()
            self.assertTrue(
                rep_io["stop_reason"] == "persistence_error"
                or any("simulated_disk_full" in f for f in rep_io["failures"])
            )

    def test_session_lock_prevents_concurrent_shadow_sessions(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            lock1 = ShadowSessionLock(root)
            lock2 = ShadowSessionLock(root)
            lock1.acquire("session_a")
            try:
                self.assertTrue(ShadowSessionLock.is_locked(root))
                with self.assertRaises(ShadowSessionConflictError):
                    lock2.acquire("session_b")
            finally:
                lock1.release()
            self.assertFalse(ShadowSessionLock.is_locked(root))


if __name__ == "__main__":
    unittest.main()
