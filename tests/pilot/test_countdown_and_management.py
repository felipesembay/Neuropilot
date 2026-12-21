"""Regression tests for E06-I2 Countdown, X11 region validation, and Shadow Session trash/restore/purge."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import time
import unittest

from fastapi.testclient import TestClient

from neuropilot.explorer.app import create_app
from neuropilot.explorer.pilot_api import PilotManager
from neuropilot.pilot.capture import (
    MockHumanControlReader,
    ReplayFrameSource,
    verify_simulator_in_region,
)
from neuropilot.pilot.config import ShadowRuntimeConfig
from neuropilot.pilot.session import (
    ShadowSessionLock,
    discover_shadow_sessions,
)
from neuropilot.pilot.shadow import ShadowModeRunner
from neuropilot.recorder.config import WindowRegion
from tests.pilot.test_inference_engine import _save_synthetic_checkpoint
from tests.pilot.test_shadow_runtime import _make_frames


class TestCountdownX11AndShadowManagement(unittest.TestCase):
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
        self.fail(f"Did not return to idle within {timeout_s}s: {last}")

    def test_countdown_then_normal_start_separates_preparation_and_active_duration(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            models_root = root / "models"
            sessions_root = root / "shadow_sessions"
            ckpt = _save_synthetic_checkpoint(models_root, "bc01_cd_ok")
            cfg = ShadowRuntimeConfig(device="cpu", warmup_iterations=1, record_video=False)

            src = ReplayFrameSource(_make_frames(6), target_hz=20.0, paced=True, loop=True)
            ctrl = MockHumanControlReader(sample_hz=120.0)
            runner = ShadowModeRunner(
                config=cfg,
                checkpoint_id_or_path=ckpt,
                session_id="shadow_cd_normal",
                duration_s=0.45,
                countdown_s=0.35,
                frame_source=src,
                controller_reader=ctrl,
                sessions_root=sessions_root,
                models_root=models_root,
                experiments_root=root / "exp",
            )
            dir_existed_during_countdown = False

            def _watch():
                nonlocal dir_existed_during_countdown
                deadline = time.monotonic() + 2.0
                while time.monotonic() < deadline:
                    snap = runner.live_snapshot()
                    if snap["state"] == "countdown":
                        dir_existed_during_countdown = (sessions_root / "shadow_cd_normal").exists()
                        return
                    time.sleep(0.02)

            watcher = threading.Thread(target=_watch, daemon=True)
            watcher.start()
            report = runner.run()
            watcher.join(timeout=2.0)

            self.assertFalse(dir_existed_during_countdown, "Session directory must NOT be created during countdown.")
            self.assertEqual(report["stop_reason"], "duration_completed")
            telem = report["telemetry"]
            self.assertGreaterEqual(telem["countdown_duration_s"], 0.30)
            self.assertGreaterEqual(telem["preparation_duration_s"], 0.30)
            # Active duration must reflect programmed ~0.45s independent of countdown
            self.assertGreaterEqual(telem["active_inference_duration_s"], 0.35)
            self.assertGreaterEqual(telem["effective_inference_hz"], 18.0)

    def test_cancel_during_countdown_creates_zero_files_and_releases_lock(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            models_root = root / "models"
            sessions_root = root / "shadow_sessions"
            ckpt = _save_synthetic_checkpoint(models_root, "bc01_cd_cancel")
            cfg = ShadowRuntimeConfig(device="cpu", warmup_iterations=1, record_video=False)

            runner = ShadowModeRunner(
                config=cfg,
                checkpoint_id_or_path=ckpt,
                session_id="shadow_cd_cancelled",
                duration_s=10.0,
                countdown_s=5.0,
                frame_source=ReplayFrameSource(_make_frames(4), target_hz=20.0, paced=True, loop=True),
                controller_reader=MockHumanControlReader(),
                sessions_root=sessions_root,
                models_root=models_root,
                experiments_root=root / "exp",
            )

            def _cancel():
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline:
                    if runner.live_snapshot()["state"] == "countdown":
                        runner.request_stop("cancelled_during_countdown")
                        return
                    time.sleep(0.02)

            t = threading.Thread(target=_cancel, daemon=True)
            t.start()
            res = runner.run()
            t.join(timeout=2.0)

            self.assertEqual(res["status"], "cancelled")
            self.assertEqual(res["stop_reason"], "cancelled_during_countdown")
            self.assertFalse((sessions_root / "shadow_cd_cancelled").exists())
            self.assertFalse(ShadowSessionLock.is_locked(sessions_root))

    def test_x11_simulator_region_validation_read_only(self) -> None:
        tree_output = (
            '  0x03a00001 "FPV Drone Simulator": ("fpv" "FPV")  1920x1080+1920+0  +1920+0\n'
            '  0x03a00002 "Visual Studio Code": ("code" "Code")  1920x1080+0+0  +0+0\n'
        )
        win_info_visible = (
            "  Absolute upper-left X:  1920\n"
            "  Absolute upper-left Y:  0\n"
            "  Width: 1920\n"
            "  Height: 1080\n"
            "  Map State: IsViewable\n"
        )
        win_info_hidden = (
            "  Absolute upper-left X:  1920\n"
            "  Absolute upper-left Y:  0\n"
            "  Width: 1920\n"
            "  Height: 1080\n"
            "  Map State: IsUnMapped\n"
        )

        def _runner_visible(cmd: list[str]) -> str:
            return tree_output if "-tree" in cmd else win_info_visible

        def _runner_hidden(cmd: list[str]) -> str:
            return tree_output if "-tree" in cmd else win_info_hidden

        # Correct monitor (DP-2 at +1920,0) -> passes
        ok_good, _ = verify_simulator_in_region(
            WindowRegion(1920, 0, 1920, 1080, ":1"), runner=_runner_visible
        )
        self.assertTrue(ok_good)

        # Wrong monitor (DP-1 at +0,0 where VSCode is) -> clearly rejected
        ok_wrong, msg_wrong = verify_simulator_in_region(
            WindowRegion(0, 0, 1920, 1080, ":1"), runner=_runner_visible
        )
        self.assertFalse(ok_wrong)
        self.assertIn("fora da região selecionada", msg_wrong)

        # Minimized / unviewable simulator -> clearly rejected
        ok_hid, msg_hid = verify_simulator_in_region(
            WindowRegion(1920, 0, 1920, 1080, ":1"), runner=_runner_hidden
        )
        self.assertFalse(ok_hid)
        self.assertIn("não está visível", msg_hid)

    def test_api_countdown_cancel_concurrent_block_and_trash_restore_purge(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sessions_root = root / "sessions"
            sessions_root.mkdir()
            shadow_root = root / "shadow_sessions"
            models_root = root / "models"
            exp_root = root / "experiments"
            _save_synthetic_checkpoint(models_root, "bc01_mgmt_s42", action_representation="normalized_tanh")

            def _factory(**kwargs):
                cfg = ShadowRuntimeConfig(
                    **{**kwargs["config"].to_dict(), "device": "cpu", "warmup_iterations": 1, "record_video": False}
                )
                kwargs["config"] = cfg
                kwargs["frame_source"] = ReplayFrameSource(_make_frames(4), target_hz=25.0, paced=True, loop=True)
                kwargs["controller_reader"] = MockHumanControlReader(sample_hz=120.0)
                return ShadowModeRunner(**kwargs)

            mgr = PilotManager(
                sessions_root=shadow_root,
                models_root=models_root,
                experiments_root=exp_root,
                runner_factory=_factory,
            )
            app = create_app(root=sessions_root, pilot_manager=mgr)

            with TestClient(app, base_url="http://127.0.0.1:8765") as client:
                headers = self._csrf_headers(client)

                # 1. Start with countdown=3s -> concurrent start blocked -> cancel during countdown
                r_cd = client.post(
                    "/api/v1/pilot/start",
                    headers=headers,
                    json={
                        "checkpoint_id": "bc01_mgmt_s42",
                        "region": "0,0,640,480",
                        "session_id": "shadow_cd_api_cancel",
                        "duration_s": 5.0,
                        "countdown_s": 3,
                        "precision": "fp32",
                        "record_video": False,
                    },
                )
                self.assertEqual(r_cd.status_code, 200)
                # Wait briefly for countdown state
                time.sleep(0.15)
                r_dup_conc = client.post(
                    "/api/v1/pilot/start",
                    headers=headers,
                    json={
                        "checkpoint_id": "bc01_mgmt_s42",
                        "region": "0,0,640,480",
                        "session_id": "shadow_cd_api_other",
                        "duration_s": 5.0,
                        "countdown_s": 0,
                        "precision": "fp32",
                        "record_video": False,
                    },
                )
                self.assertEqual(r_dup_conc.status_code, 409)
                client.post("/api/v1/pilot/stop", headers=headers, json={"reason": "cancelled_ui"})
                st_cancel = self._wait_idle(client)
                self.assertEqual(st_cancel["state"], "cancelled")
                self.assertFalse((shadow_root / "shadow_cd_api_cancel").exists())

                # 2. Run a real short session -> cannot discard while active -> completes -> discard -> restore -> discard -> purge
                r_run = client.post(
                    "/api/v1/pilot/start",
                    headers=headers,
                    json={
                        "checkpoint_id": "bc01_mgmt_s42",
                        "region": "0,0,640,480",
                        "session_id": "shadow_mgmt_01",
                        "duration_s": 0.4,
                        "countdown_s": 0,
                        "precision": "fp32",
                        "record_video": False,
                    },
                )
                self.assertEqual(r_run.status_code, 200)
                # Attempt to discard active session MUST fail with HTTP 409
                r_active_del = client.post(
                    "/api/v1/pilot/management/preview",
                    headers=headers,
                    json={"name": "shadow_mgmt_01", "action": "discard"},
                )
                self.assertEqual(r_active_del.status_code, 409)

                self._wait_idle(client)

                # Discard -> moves to trash
                p_disc = client.post(
                    "/api/v1/pilot/management/preview",
                    headers=headers,
                    json={"name": "shadow_mgmt_01", "action": "discard"},
                )
                self.assertEqual(p_disc.status_code, 200)
                c_disc = client.post(
                    "/api/v1/pilot/management/confirm",
                    headers=headers,
                    json={"name": "shadow_mgmt_01", "action": "discard", "token": p_disc.json()["token"]},
                )
                self.assertEqual(c_disc.status_code, 200)
                self.assertEqual(len(client.get("/api/v1/pilot/sessions").json()["sessions"]), 0)
                self.assertEqual(len(client.get("/api/v1/pilot/trash").json()["sessions"]), 1)

                # Restore -> back to active sessions
                p_rest = client.post(
                    "/api/v1/pilot/management/preview",
                    headers=headers,
                    json={"name": "shadow_mgmt_01", "action": "restore"},
                )
                self.assertEqual(p_rest.status_code, 200)
                c_rest = client.post(
                    "/api/v1/pilot/management/confirm",
                    headers=headers,
                    json={"name": "shadow_mgmt_01", "action": "restore", "token": p_rest.json()["token"]},
                )
                self.assertEqual(c_rest.status_code, 200)
                self.assertEqual(len(client.get("/api/v1/pilot/sessions").json()["sessions"]), 1)
                self.assertEqual(len(client.get("/api/v1/pilot/trash").json()["sessions"]), 0)

                # Discard again -> Permanent purge
                p_disc2 = client.post(
                    "/api/v1/pilot/management/preview",
                    headers=headers,
                    json={"name": "shadow_mgmt_01", "action": "discard"},
                )
                client.post(
                    "/api/v1/pilot/management/confirm",
                    headers=headers,
                    json={"name": "shadow_mgmt_01", "action": "discard", "token": p_disc2.json()["token"]},
                )
                p_purge = client.post(
                    "/api/v1/pilot/management/preview",
                    headers=headers,
                    json={"name": "shadow_mgmt_01", "action": "purge"},
                )
                self.assertEqual(p_purge.status_code, 200)
                c_purge = client.post(
                    "/api/v1/pilot/management/confirm",
                    headers=headers,
                    json={"name": "shadow_mgmt_01", "action": "purge", "token": p_purge.json()["token"]},
                )
                self.assertEqual(c_purge.status_code, 200)
                self.assertEqual(len(client.get("/api/v1/pilot/trash").json()["sessions"]), 0)
                self.assertFalse((shadow_root / "shadow_mgmt_01").exists())

    def test_legacy_compromised_session_flagged_without_modifying_files(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sdir = root / "shadow_legacy_01"
            sdir.mkdir()
            meta_bytes = json.dumps(
                {
                    "session_id": "shadow_legacy_01",
                    "status": "completed",
                    "stop_reason": "duration_completed",
                    "failures": ["controller_disconnected"],
                }
            ).encode("utf-8")
            qr_bytes = json.dumps(
                {
                    "report_version": "1.0",
                    "stop_reason": "duration_completed",
                    "failures": ["controller_disconnected"],
                    "predictions_total_rows": 1000,
                    "predictions_valid_rows": 1000,
                    "telemetry": {"elapsed_s": 69.2, "effective_inference_hz": 17.3},
                    "behavioral_metrics": {
                        "causal_capture_aligned": {"n_valid_samples": 125}
                    },
                }
            ).encode("utf-8")
            (sdir / "metadata.json").write_bytes(meta_bytes)
            (sdir / "quality_report.json").write_bytes(qr_bytes)

            listed = discover_shadow_sessions(root)
            self.assertEqual(len(listed), 1)
            row = listed[0]
            self.assertTrue(row["legacy_metrics"])
            self.assertEqual(row["technical_status"], "compromised")
            self.assertAlmostEqual(row["valid_human_assoc_pct"], 12.5, places=1)
            # Files on disk remain byte-for-byte untouched
            self.assertEqual((sdir / "metadata.json").read_bytes(), meta_bytes)
            self.assertEqual((sdir / "quality_report.json").read_bytes(), qr_bytes)


if __name__ == "__main__":
    unittest.main()
