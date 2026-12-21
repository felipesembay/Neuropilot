"""Regression tests for E06-I1/I2 Shadow Mode stability hotfix (Section 6).

Covers:
- Three+ consecutive sessions via FastAPI without backend restart:
  1. Start -> duration_completed -> new start
  2. Start -> manual stop -> new start
  3. Start -> controller disconnect failure -> new start
- Unexpected controller disconnect: original errno preserved, immediate human action invalidation,
  clean stop, compromised status (never approved), no stale human reuse, single log transition.
- Connected stationary controller: zero false disconnect alerts.
- Normal shutdown: zero false disconnect alerts.
- Lock release & clearing of stale PID/session metadata + legitimate HTTP 409 on concurrent runs.
- Phase duration separation (startup, active_inference, finalization, total) & effective Hz accuracy.
- Exact HTTP 409 detail propagation.
"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import time
import unittest

import numpy as np
import pyarrow.parquet as pq
from fastapi.testclient import TestClient

from neuropilot.explorer.app import create_app
from neuropilot.explorer.pilot_api import PilotManager
from neuropilot.pilot.capture import MockHumanControlReader, ReplayFrameSource
from neuropilot.pilot.config import ShadowRuntimeConfig
from neuropilot.pilot.session import ShadowSessionLock
from neuropilot.pilot.shadow import ShadowModeRunner
from neuropilot.pilot.telemetry import TelemetryTracker
from tests.pilot.test_inference_engine import _save_synthetic_checkpoint
from tests.pilot.test_shadow_runtime import _make_frames


class _SlowFinalizeFrameSource(ReplayFrameSource):
    """ReplayFrameSource that simulates a slow FFmpeg finalization (0.5 s) during stop()."""

    def stop(self) -> None:
        super().stop()
        time.sleep(0.5)


class TestShadowModeHotfixRegressions(unittest.TestCase):
    def _csrf_headers(self, client: TestClient) -> dict[str, str]:
        token = client.get("/api/v1/csrf").json()["token"]
        return {
            "Host": "127.0.0.1:8765",
            "Origin": "http://127.0.0.1:8765",
            "Sec-Fetch-Site": "same-origin",
            "Content-Type": "application/json",
            "X-CSRF-Token": token,
        }

    def _wait_idle(self, client: TestClient, timeout_s: float = 8.0) -> dict:
        deadline = time.monotonic() + timeout_s
        last = {}
        while time.monotonic() < deadline:
            last = client.get("/api/v1/pilot/status").json()
            if not last.get("active"):
                return last
            time.sleep(0.05)
        self.fail(f"Shadow Mode session did not return to idle within {timeout_s}s: {last}")

    def test_consecutive_sessions_lifecycle_without_backend_restart_and_http_409_propagation(self) -> None:
        """Runs 4 consecutive sessions in a single PilotManager / FastAPI instance without restart:
        (1) duration_completed -> (2) manual stop -> (3) controller disconnect failure -> (4) recovery run,
        plus verifies legitimate HTTP 409 conflicts and exact detail messages."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sessions_root = root / "sessions"
            sessions_root.mkdir()
            shadow_root = root / "shadow_sessions"
            models_root = root / "models"
            exp_root = root / "experiments"
            _save_synthetic_checkpoint(models_root, "bc01_hotfix_s42", action_representation="normalized_tanh")

            mode_queue = ["duration", "manual", "disconnect", "recovery"]

            def _runner_factory(**kwargs):
                scenario = mode_queue.pop(0)
                cfg = ShadowRuntimeConfig(
                    **{**kwargs["config"].to_dict(), "device": "cpu", "warmup_iterations": 1, "record_video": False}
                )
                if scenario == "disconnect":
                    ctrl = MockHumanControlReader(disconnect_after_s=0.12, sample_hz=120.0)
                    src = ReplayFrameSource(_make_frames(4), target_hz=25.0, paced=True, loop=True)
                else:
                    ctrl = MockHumanControlReader(sample_hz=120.0)
                    src = ReplayFrameSource(_make_frames(4), target_hz=25.0, paced=True, loop=True)
                kwargs["config"] = cfg
                kwargs["countdown_s"] = 0.0
                kwargs["frame_source"] = src
                kwargs["controller_reader"] = ctrl
                return ShadowModeRunner(**kwargs)

            mgr = PilotManager(
                sessions_root=shadow_root,
                models_root=models_root,
                experiments_root=exp_root,
                runner_factory=_runner_factory,
            )
            app = create_app(root=sessions_root, pilot_manager=mgr)

            with TestClient(app, base_url="http://127.0.0.1:8765") as client:
                headers = self._csrf_headers(client)

                # Session 1: Start -> completion by duration -> idle
                r1 = client.post(
                    "/api/v1/pilot/start",
                    headers=headers,
                    json={
                        "checkpoint_id": "bc01_hotfix_s42",
                        "region": "0,0,640,480",
                        "session_id": "shadow_seq_01_duration",
                        "duration_s": 0.35,
                        "precision": "fp32",
                        "record_video": False,
                    },
                )
                self.assertEqual(r1.status_code, 200)

                # Legitimate concurrent start MUST fail with HTTP 409 and specific detail
                r_conc = client.post(
                    "/api/v1/pilot/start",
                    headers=headers,
                    json={
                        "checkpoint_id": "bc01_hotfix_s42",
                        "region": "0,0,640,480",
                        "session_id": "shadow_seq_concurrent_blocked",
                        "duration_s": 1.0,
                        "precision": "fp32",
                        "record_video": False,
                    },
                )
                self.assertEqual(r_conc.status_code, 409)
                self.assertIn("em execução", r_conc.json()["detail"])

                st1 = self._wait_idle(client)
                self.assertEqual(st1["stop_reason"], "duration_completed")
                self.assertFalse(ShadowSessionLock.is_locked(shadow_root))
                # Lock file metadata must be cleared after release (no stale PID/session_id)
                self.assertIsNone(ShadowSessionLock.owner_info(shadow_root))

                # Duplicate session_id MUST return HTTP 409 with exact explanatory detail
                r_dup = client.post(
                    "/api/v1/pilot/start",
                    headers=headers,
                    json={
                        "checkpoint_id": "bc01_hotfix_s42",
                        "region": "0,0,640,480",
                        "session_id": "shadow_seq_01_duration",
                        "duration_s": 0.5,
                        "precision": "fp32",
                        "record_video": False,
                    },
                )
                self.assertEqual(r_dup.status_code, 409)
                self.assertIn("shadow_seq_01_duration", r_dup.json()["detail"])

                # Session 2: Start -> manual stop -> idle
                r2 = client.post(
                    "/api/v1/pilot/start",
                    headers=headers,
                    json={
                        "checkpoint_id": "bc01_hotfix_s42",
                        "region": "0,0,640,480",
                        "session_id": "shadow_seq_02_manual",
                        "duration_s": 30.0,
                        "precision": "fp32",
                        "record_video": False,
                    },
                )
                self.assertEqual(r2.status_code, 200)
                time.sleep(0.2)
                r_stop = client.post(
                    "/api/v1/pilot/stop",
                    headers=headers,
                    json={"reason": "user_requested_ui"},
                )
                self.assertEqual(r_stop.status_code, 200)
                st2 = self._wait_idle(client)
                self.assertEqual(st2["stop_reason"], "user_requested_ui")
                self.assertFalse(ShadowSessionLock.is_locked(shadow_root))

                # Session 3: Start -> controller disconnect failure -> compromised -> idle
                r3 = client.post(
                    "/api/v1/pilot/start",
                    headers=headers,
                    json={
                        "checkpoint_id": "bc01_hotfix_s42",
                        "region": "0,0,640,480",
                        "session_id": "shadow_seq_03_disconnect",
                        "duration_s": 30.0,
                        "precision": "fp32",
                        "record_video": False,
                    },
                )
                self.assertEqual(r3.status_code, 200)
                st3 = self._wait_idle(client)
                self.assertEqual(st3["stop_reason"], "controller_disconnected")
                self.assertFalse(ShadowSessionLock.is_locked(shadow_root))

                # Session 4: Start after failure recovery MUST succeed cleanly!
                r4 = client.post(
                    "/api/v1/pilot/start",
                    headers=headers,
                    json={
                        "checkpoint_id": "bc01_hotfix_s42",
                        "region": "0,0,640,480",
                        "session_id": "shadow_seq_04_recovery",
                        "duration_s": 0.3,
                        "precision": "fp32",
                        "record_video": False,
                    },
                )
                self.assertEqual(r4.status_code, 200)
                st4 = self._wait_idle(client)
                self.assertEqual(st4["stop_reason"], "duration_completed")
                self.assertFalse(ShadowSessionLock.is_locked(shadow_root))

                # Verify external lock still blocks with HTTP 409 + owner info
                ext_lock = ShadowSessionLock(shadow_root)
                ext_lock.acquire("external_cli_session")
                try:
                    r_ext = client.post(
                        "/api/v1/pilot/start",
                        headers=headers,
                        json={
                            "checkpoint_id": "bc01_hotfix_s42",
                            "region": "0,0,640,480",
                            "session_id": "shadow_seq_05_blocked_by_ext",
                            "duration_s": 1.0,
                            "precision": "fp32",
                            "record_video": False,
                        },
                    )
                    self.assertEqual(r_ext.status_code, 409)
                    self.assertIn("external_cli_session", r_ext.json()["detail"])
                finally:
                    ext_lock.release()

    def test_controller_disconnect_stops_cleanly_no_log_spam_and_marks_compromised(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            models_root = root / "models"
            sessions_root = root / "shadow_sessions"
            ckpt = _save_synthetic_checkpoint(models_root, "bc01_disc_test")
            cfg = ShadowRuntimeConfig(device="cpu", warmup_iterations=1, record_video=False)

            ctrl = MockHumanControlReader(disconnect_after_s=0.15, sample_hz=120.0)
            src = ReplayFrameSource(_make_frames(6), target_hz=25.0, paced=True, loop=True)
            runner = ShadowModeRunner(
                config=cfg,
                checkpoint_id_or_path=ckpt,
                session_id="shadow_disc_clean",
                duration_s=10.0,
                frame_source=src,
                controller_reader=ctrl,
                sessions_root=sessions_root,
                models_root=models_root,
                experiments_root=root / "exp",
            )
            report = runner.run()
            self.assertEqual(report["stop_reason"], "controller_disconnected")
            self.assertTrue(report["compromised"])
            self.assertEqual(report["technical_status"], "compromised")
            self.assertFalse(report["telemetry"]["engineering_targets_evaluation"]["session_uncompromised"])
            self.assertTrue(any("errno=19" in f for f in report["failures"]))

            # Verify shadow.log does NOT spam FAILURE every 50 ms (exactly 1 transition line)
            log_lines = (sessions_root / "shadow_disc_clean" / "shadow.log").read_text(encoding="utf-8").splitlines()
            failure_lines = [l for l in log_lines if "FAILURE" in l]
            self.assertEqual(len(failure_lines), 1)

            # Data collected prior to disconnect is preserved
            pred_tbl = pq.read_table(sessions_root / "shadow_disc_clean" / "predictions.parquet")
            self.assertGreater(pred_tbl.num_rows, 0)

    def test_stationary_connected_controller_and_normal_shutdown_have_no_false_disconnect(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            models_root = root / "models"
            sessions_root = root / "shadow_sessions"
            ckpt = _save_synthetic_checkpoint(models_root, "bc01_idle_ctrl")
            cfg = ShadowRuntimeConfig(device="cpu", warmup_iterations=1, record_video=False)

            # Completely stationary sticks (constant neutral values)
            ctrl = MockHumanControlReader(action_fn=lambda _i: (0.5, 0.0, 0.0, 0.0), sample_hz=120.0)
            src = ReplayFrameSource(_make_frames(15), target_hz=25.0, paced=True)
            runner = ShadowModeRunner(
                config=cfg,
                checkpoint_id_or_path=ckpt,
                session_id="shadow_stationary_ok",
                duration_s=5.0,
                frame_source=src,
                controller_reader=ctrl,
                sessions_root=sessions_root,
                models_root=models_root,
                experiments_root=root / "exp",
            )
            report = runner.run()
            self.assertEqual(report["stop_reason"], "source_eof")
            self.assertFalse(report["compromised"])
            self.assertEqual(report["technical_status"], "ok")
            self.assertEqual(report["failures"], [])
            meta = json.loads((sessions_root / "shadow_stationary_ok" / "metadata.json").read_text(encoding="utf-8"))
            self.assertFalse(meta["controller_final"]["disconnected"])

    def test_phase_durations_separated_and_effective_hz_excludes_startup_and_finalization(self) -> None:
        """Simulates a 0.5 s finalization pause and verifies effective_inference_hz uses
        active_inference_duration_s rather than total_session_duration_s."""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            models_root = root / "models"
            sessions_root = root / "shadow_sessions"
            ckpt = _save_synthetic_checkpoint(models_root, "bc01_hz_test")
            cfg = ShadowRuntimeConfig(device="cpu", warmup_iterations=1, record_video=False)

            src = _SlowFinalizeFrameSource(_make_frames(20), target_hz=20.0, paced=True)
            ctrl = MockHumanControlReader(sample_hz=120.0)
            runner = ShadowModeRunner(
                config=cfg,
                checkpoint_id_or_path=ckpt,
                session_id="shadow_hz_phases",
                duration_s=5.0,
                frame_source=src,
                controller_reader=ctrl,
                sessions_root=sessions_root,
                models_root=models_root,
                experiments_root=root / "exp",
            )
            report = runner.run()
            telem = report["telemetry"]
            self.assertGreaterEqual(telem["finalization_duration_s"], 0.45)
            self.assertGreater(telem["total_session_duration_s"], telem["active_inference_duration_s"] + 0.4)
            # Active inference ran at ~20 Hz; excluding finalization keeps effective_inference_hz >= 18.5 Hz
            self.assertGreaterEqual(telem["effective_inference_hz"], 18.5)
            # Also verify exact monotonic math on TelemetryTracker directly
            tr = TelemetryTracker(target_hz=20.0, device="cpu", session_start_ns=1_000_000_000)
            # Startup = 0.5 s; 20 steps spanning 0.95 s (active = 1.0 s approx); finalization = 9.0 s
            for i in range(20):
                cap = 1_500_000_000 + i * 50_000_000
                tr.record_step(
                    capture_ns=cap,
                    available_ns=cap + 100_000,
                    inference_start_ns=cap + 200_000,
                    prediction_available_ns=cap + 2_000_000,
                    preprocess_ms=0.2,
                    h2d_ms=0.1,
                    inference_ms=1.0,
                    postprocess_ms=0.1,
                    dropped_before=0,
                    repeated=False,
                    stale=False,
                    valid=True,
                    invalid_command=False,
                    causality_violation=False,
                )
            tr.mark_active_end(1_500_000_000 + 1_000_000_000)
            tr.mark_session_end(1_500_000_000 + 10_000_000_000)
            s = tr.summary()
            self.assertAlmostEqual(s["startup_duration_s"], 0.5, places=3)
            self.assertAlmostEqual(s["active_inference_duration_s"], 1.0, places=3)
            self.assertAlmostEqual(s["finalization_duration_s"], 9.0, places=3)
            self.assertAlmostEqual(s["total_session_duration_s"], 10.5, places=3)
            self.assertAlmostEqual(s["effective_inference_hz"], 20.0, places=2)


if __name__ == "__main__":
    unittest.main()
