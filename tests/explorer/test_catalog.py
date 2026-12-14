import asyncio
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from neuropilot.explorer.app import create_app
from neuropilot.recorder import session_guard as guard
from neuropilot.recorder.annotations import content_digest
from neuropilot.recorder.storage import FRAMES_SCHEMA


class CatalogTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "sessions"
        self.session = self.root / "flight"
        self.session.mkdir(parents=True)
        self.meta = {"session_id": "flight", "schema_version": "1.4", "session_status": "interrupted"}
        self.write("metadata.json", self.meta)
        self.api = httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(self.root)),
                                     base_url="http://127.0.0.1/api/v1/")
        self.addAsyncCleanup(self.api.aclose)

    def write(self, name, data):
        (self.session / name).write_text(json.dumps(data))

    async def test_partial_session_and_auxiliary_directories(self):
        (self.root / "reports").mkdir()
        (self.root / "reports/quality_report.json").write_text("{}")
        rows = (await self.api.get("sessions")).json()
        self.assertEqual([r["session_id"] for r in rows], ["flight"])
        self.assertEqual(rows[0]["session_status"], "interrupted")
        self.assertIsNone(rows[0]["frames"])
        self.assertEqual(rows[0]["eligible_frames"], 0)
        self.assertNotIn("actions", rows[0])
        self.assertIn("actions", (await self.api.get("sessions/flight")).json())

    async def test_no_writes_or_external_hosts(self):
        for method in ("POST", "PUT", "DELETE", "PATCH"):
            self.assertEqual((await self.api.request(method, "sessions/flight")).status_code, 405)
        self.assertEqual((await self.api.get("sessions", headers={"host": "outside"})).status_code, 400)

    async def test_paths_and_links(self):
        external = self.root.parent / "external"
        external.mkdir()
        (external / "metadata.json").write_text("{}")
        (self.root / "outside").symlink_to(external)
        (self.session / "quality_report.json").symlink_to(external / "metadata.json")
        for suspect in ("outside", "flight", "%2E%2E", "..%2Fexternal", "%2Fetc%2Fpasswd", "a%5Cb"):
            self.assertEqual((await self.api.get("sessions/" + suspect)).status_code, 404)
        self.assertEqual((await self.api.get("sessions")).json(), [])

    async def test_terminal_rejection_overrides_stale_approval(self):
        self.write("metadata.json", dict(self.meta, eligible_for_training=True))
        self.write("quality_report.json", dict(self.meta, provisional=False, eligible_for_training=True))
        self.write("rejection.json", {"reasons": ["checksum_mismatch"]})
        detail = (await self.api.get("sessions/flight")).json()
        self.assertFalse(detail["eligible_for_training"])
        self.assertIn("terminal_structural_rejection", detail["rejection_reasons"])

    async def test_legacy_and_malformed_report(self):
        self.write("metadata.json", dict(self.meta, schema_version="1.3"))
        (self.session / "quality_report.json").write_text("{")
        detail = (await self.api.get("sessions/flight")).json()
        self.assertTrue(detail["legacy"])
        self.assertEqual(detail["technical_status"], "unknown")
        self.assertFalse(detail["eligible_for_training"])

    async def test_missing_root_remains_absent(self):
        root = self.root / "missing"
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=create_app(root)),
                                     base_url="http://127.0.0.1") as client:
            self.assertEqual((await client.get("/api/v1/sessions")).json(), [])
        self.assertFalse(root.exists())

    async def test_published_positive_is_light_and_fails_closed(self):
        meta = dict(self.meta, session_status="completed", eligible_for_training=True,
                    rejection_reasons=[], target_fps=60)
        self.write("metadata.json", meta)
        self.write("capture_evidence.json", meta)
        row = {field.name: (None if field.nullable else
                            "flight" if pa.types.is_string(field.type) else
                            True if pa.types.is_boolean(field.type) else 1)
               for field in FRAMES_SCHEMA}
        pq.write_table(pa.Table.from_pylist([row], schema=FRAMES_SCHEMA), self.session / "frames.parquet")
        for name in ("session.mp4", "actions.parquet", "dataset.parquet"):
            (self.session / name).write_bytes(b"data")
        artifacts = {name: dict(checksum="match", sha256=name, bytes=(self.session / name).stat().st_size)
                     for name in ("session.mp4", "frames.parquet", "actions.parquet", "dataset.parquet")}
        digest = content_digest("flight", (), {n: n for n in ("session.mp4", "frames.parquet")})
        (self.session / "annotations.jsonl").write_text(json.dumps(dict(
            type="review", session_id="flight", origin="test", status="approved", content_digest=digest)))
        report = dict(meta, provisional=False, technical_status="approved", semantic_review="approved",
                      frames=dict(total=1, temporally_valid=1, semantically_excluded=0, training_candidates=1),
                      integrity=dict(artifacts=artifacts), semantic=dict(content_digest=digest))
        self.write("quality_report.json", report)

        async def detail():
            return (await self.api.get("sessions/flight")).json()

        with patch("neuropilot.recorder.validator.validate_session",
                   side_effect=AssertionError("navegação não revalida")):
            self.assertEqual((await detail())["eligible_frames"], 1)
        # Mesmo tamanho, escrito depois do parecer: deixa de ser exibida como elegível.
        later = (self.session / "quality_report.json").stat().st_mtime_ns + 10**9
        os.utime(self.session / "session.mp4", ns=(later, later))
        self.assertIn("artifact_changed_after_verdict", (await detail())["rejection_reasons"])
        os.utime(self.session / "session.mp4", ns=(0, 0))
        (self.session / "session.mp4").write_bytes(b"other size")
        os.utime(self.session / "session.mp4", ns=(0, 0))
        self.assertEqual((await detail())["eligible_frames"], 0)
        (self.session / "session.mp4").write_bytes(b"data")
        os.utime(self.session / "session.mp4", ns=(0, 0))
        (self.session / "annotations.jsonl").unlink()
        stale = await detail()
        self.assertEqual((stale["eligible_frames"], stale["semantic_review"]), (0, "pending"))
        self.write("quality_report.json", dict(report, frames=dict(report["frames"], temporally_valid=0)))
        self.assertIn("catalog_conflict", (await detail())["rejection_reasons"])

    async def test_catalog_does_not_wait_for_locks(self):
        area = self.root.parent
        with guard.session_lock(area), guard.session_lock(self.session):
            response = await asyncio.wait_for(self.api.get("sessions"), 5)
        self.assertEqual([r["session_id"] for r in response.json()], ["flight"])


if __name__ == "__main__":
    unittest.main()
