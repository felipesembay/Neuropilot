"""FastAPI endpoint tests for Explorer Autonomous Pilot (Shadow Mode) routes."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from fastapi.testclient import TestClient

from neuropilot.explorer.app import create_app
from neuropilot.explorer.pilot_api import PilotManager
from neuropilot.pilot.capture import MockHumanControlReader, ReplayFrameSource
from neuropilot.pilot.contracts import ANNOTATION_CATEGORIES, SHADOW_MODE_BANNER
from neuropilot.pilot.shadow import ShadowModeRunner
from tests.pilot.test_inference_engine import _save_synthetic_checkpoint
from tests.pilot.test_shadow_runtime import _make_frames


class TestPilotExplorerAPI(unittest.TestCase):
    def _csrf_headers(self, client: TestClient) -> dict[str, str]:
        token = client.get("/api/v1/csrf").json()["token"]
        return {
            "Host": "127.0.0.1:8765",
            "Origin": "http://127.0.0.1:8765",
            "Sec-Fetch-Site": "same-origin",
            "Content-Type": "application/json",
            "X-CSRF-Token": token,
        }

    def test_pilot_api_models_status_sessions_annotations_and_no_actuation_routes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            sessions_root = root / "sessions"
            sessions_root.mkdir()
            shadow_root = root / "shadow_sessions"
            models_root = root / "models"
            exp_root = root / "experiments"
            ckpt = _save_synthetic_checkpoint(models_root, "bc01_v5b_api", action_representation="normalized_tanh")

            # Pre-create one completed Shadow Mode session in isolated root
            from neuropilot.pilot.config import ShadowRuntimeConfig

            ShadowModeRunner(
                config=ShadowRuntimeConfig(device="cpu", warmup_iterations=1, record_video=False),
                checkpoint_id_or_path=ckpt,
                session_id="shadow_api_01",
                frame_source=ReplayFrameSource(_make_frames(12), target_hz=60.0, paced=False),
                controller_reader=MockHumanControlReader(),
                sessions_root=shadow_root,
                models_root=models_root,
                experiments_root=exp_root,
            ).run()

            mgr = PilotManager(
                sessions_root=shadow_root,
                models_root=models_root,
                experiments_root=exp_root,
            )
            app = create_app(root=sessions_root, pilot_manager=mgr)

            # Verify ZERO autonomous actuation routes exist on the FastAPI app
            route_paths = [getattr(r, "path", "") for r in app.routes]
            for forbidden in ("actuate", "uinput", "autonomous/enable", "takeover"):
                for rp in route_paths:
                    self.assertNotIn(forbidden, rp.lower())

            with TestClient(app, base_url="http://127.0.0.1:8765") as client:
                # 1. GET /api/v1/pilot/models
                r_models = client.get("/api/v1/pilot/models")
                self.assertEqual(r_models.status_code, 200)
                body = r_models.json()
                self.assertEqual(body["banner"], SHADOW_MODE_BANNER)
                self.assertEqual(len(body["models"]), 1)
                self.assertEqual(body["models"][0]["checkpoint_id"], "bc01_v5b_api")

                # 2. GET /api/v1/pilot/status
                r_st = client.get("/api/v1/pilot/status")
                self.assertEqual(r_st.status_code, 200)
                self.assertEqual(r_st.json()["simulator_commands_sent"], 0)
                self.assertEqual(r_st.json()["banner"], SHADOW_MODE_BANNER)

                # 3. GET /api/v1/pilot/sessions + detail + int64 string samples
                r_sess = client.get("/api/v1/pilot/sessions")
                self.assertEqual(r_sess.status_code, 200)
                self.assertEqual(len(r_sess.json()["sessions"]), 1)

                r_det = client.get("/api/v1/pilot/sessions/shadow_api_01")
                self.assertEqual(r_det.status_code, 200)
                self.assertEqual(r_det.json()["session_id"], "shadow_api_01")

                r_smp = client.get("/api/v1/pilot/sessions/shadow_api_01/samples")
                self.assertEqual(r_smp.status_code, 200)
                smp_rows = r_smp.json()["samples"]
                self.assertGreater(len(smp_rows), 0)
                self.assertIsInstance(smp_rows[0]["capture_timestamp_ns"], str)

                # 4. CSRF enforced on write endpoints
                r_unauth = client.post(
                    "/api/v1/pilot/sessions/shadow_api_01/annotations",
                    json={"category": ANNOTATION_CATEGORIES[0], "start_s": 0.0, "end_s": 1.0, "note": "x"},
                )
                self.assertEqual(r_unauth.status_code, 403)

                # 5. Annotations CRUD with valid CSRF headers
                headers = self._csrf_headers(client)
                r_add = client.post(
                    "/api/v1/pilot/sessions/shadow_api_01/annotations",
                    headers=headers,
                    json={
                        "category": "Divergência relevante entre humano e modelo",
                        "start_s": 0.1,
                        "end_s": 0.4,
                        "note": "Throttle não reduziu",
                    },
                )
                self.assertEqual(r_add.status_code, 200)
                ann_id = r_add.json()["annotation"]["annotation_id"]

                r_del = client.post(
                    "/api/v1/pilot/sessions/shadow_api_01/annotations/delete",
                    headers=headers,
                    json={"annotation_id": ann_id},
                )
                self.assertEqual(r_del.status_code, 200)


if __name__ == "__main__":
    unittest.main()
