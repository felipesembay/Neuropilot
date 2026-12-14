"""Somente sessões sintéticas temporárias. O validador recebe a mesma fonte simulada do I4-D."""
import asyncio
import json
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch

import httpx

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "tests")]
from test_i4d import Recorded, setUpModule, tearDownModule
from neuropilot.explorer.app import create_app
from neuropilot.recorder import session_guard as guard, validator
from neuropilot.recorder.validator import iter_eligible_frames, ValidationError

ORIGIN = "http://127.0.0.1:8765"
BASE = "/api/v1/sessions/t1/curation"


def interval(a, b, **extra):
    return dict(first=a, last=b, reason="reset", **extra)


class Curation(Recorded):
    def setUp(self):
        super().setUp()
        self.root = self.root / "sessions"
        self.root.mkdir()
        self.record()
        self.before = validator.build_checksums(self.dir)
        self.times = self.capture_ns()
        self.app = create_app(self.root)
        for module in ("neuropilot.explorer.curation_store",
                       "neuropilot.recorder.validator"):
            self.enterContext(patch(module+".validate_session", lambda directory: self.validate()))

    def request(self, suffix="", body=None, *, tag=None, status=200, path=None):
        async def call():
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app),
                                         base_url=ORIGIN) as client:
                headers = {"Origin": ORIGIN, "X-CSRF-Token": (await client.get("/api/v1/csrf")).json()["token"]}
                if body is not None:
                    headers["If-Match"] = tag or self.tag
                method = "GET" if body is None else "PUT" if suffix == "/annotations" else "POST"
                return await client.request(method, path or BASE+suffix, headers=headers, json=body)
        response = asyncio.run(call())
        self.assertEqual(response.status_code, status, response.text)
        if "etag" in response.headers:
            self.tag = response.headers["etag"]
        return response.json()

    def job(self, action, ok=True):
        for _ in range(200):
            result = self.request("/jobs/"+action["id"])
            if result["done"]:
                self.assertEqual(result["ok"], ok, result)
                return self.request()
            time.sleep(.01)
        self.fail("timeout")

    def approve(self):
        self.request()
        state = self.job(self.request("/approve", {"confirm": True}, status=202))
        self.assertTrue(state["approved"], state)
        return state

    def save(self, *intervals, ok=True):
        return self.job(self.request("/annotations", dict(intervals=intervals), status=202), ok)

    def blocked(self):
        with self.assertRaises(ValidationError):
            list(iter_eligible_frames(self.dir))

    def test_edges_overlap_and_all(self):
        self.request()
        n = len(self.times)
        def preview(*items, status=200, merge=False):
            return self.request("/preview", dict(intervals=items, merge=merge), status=status)
        result = preview(interval(0, 0), interval(1, 1), interval(n-1, n-1))
        self.assertEqual(result["excluded"], 3)
        self.assertEqual(result["intervals"][0]["end_ns"], str(self.times[1]))
        self.assertEqual(result["intervals"][-1]["end_ns"], str(self.times[-1]+10**9//60))
        preview(interval(0, 1), interval(1, 3), status=422)
        preview(interval(3, 2), status=422)
        preview(interval(0, n), status=422)
        self.assertEqual(preview(interval(0, 1), interval(1, 3), merge=True)["excluded"], 4)
        self.assertEqual(self.save(interval(0, n-1))["candidates"], 0)
        self.request("/approve", {"confirm": True}, status=422)
        self.blocked()

    def test_approved_edit_etag_analytics_and_training(self):
        self.blocked()
        self.approve()
        expected = list(range(len(self.times)))
        self.assertEqual(list(iter_eligible_frames(self.dir)), expected)
        old = self.tag
        state = self.save(interval(1, 3))
        self.assertFalse(state["approved"])
        self.blocked()
        self.request("/annotations", dict(intervals=[]), tag=old, status=412)
        self.approve()
        self.assertEqual(list(iter_eligible_frames(self.dir)), expected[:1]+expected[4:])
        stats = self.request(path="/api/v1/analytics/overview")["totals"]
        self.assertEqual((stats["excluded"], stats["eligible_frames"]), (3, len(expected)-3))
        self.assertEqual(self.before, validator.build_checksums(self.dir))

    def test_crash_recovery_and_partial_publication(self):
        for point in ("persist", "validate", "publish_verdict"):
            with self.subTest(point=point):
                self.approve()
                with patch("neuropilot.explorer.curation_store."+point, side_effect=OSError("ENOSPC")):
                    state = self.save(interval(0, 1), ok=False)
                self.assertTrue(state["recovery"])
                self.assertFalse(json.loads((self.dir/"metadata.json").read_text())["eligible_for_training"])
                self.app = create_app(self.root)
                self.blocked()
                self.request()
                self.request("/approve", {"confirm": True}, status=409)
                recovered = self.job(self.request("/revalidate", {}, status=202))
                self.assertFalse(recovered["approved"] or recovered["recovery"])
                self.blocked()

    def test_digest_corruption_and_concurrent_edit(self):
        self.approve()
        ids = iter_eligible_frames(self.dir)
        self.assertEqual(next(ids), 0)
        self.request("/annotations", dict(intervals=[]), status=409)
        path = self.dir/"annotations.jsonl"
        path.write_text(path.read_text().replace('"content_digest": "', '"content_digest": "00'))
        with self.assertRaises(ValidationError):
            next(ids)
        self.blocked()
        self.approve()
        (self.dir/"session.mp4").write_bytes(b"bad")
        self.blocked()

    def test_real_cli_and_management_contention(self):
        self.request()
        command = [sys.executable, "-B", "-c", """
import sys
from neuropilot.recorder import cli
def wait(*a, **kw):
    print("locked", flush=True)
    input()
cli.validate_session = wait
cli.main(["validate", sys.argv[1]])
""", str(self.dir)]
        import os
        with subprocess.Popen(command, env=dict(os.environ, PYTHONPATH=str(ROOT/"src")),
                              stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) as proc:
            try:
                self.assertEqual(proc.stdout.readline().strip(), "locked")
                self.request("/annotations", dict(intervals=[]), status=409)
                preview = self.request(path="/api/v1/management/preview",
                                       body=dict(name="t1", action="discard"))
                self.request(path="/api/v1/management/confirm", status=409,
                             body={k: preview[k] for k in ("name","action","token")})
            finally:
                proc.kill()
        self.assertTrue(guard.incomplete(self.dir))
        self.assertTrue(self.request()["recovery"])
        self.blocked()
        self.assertFalse(self.job(self.request("/revalidate", {}, status=202))["recovery"])

    def test_unresolved_legacy_and_terminal(self):
        self.request()
        self.request("/approve", {"confirm": False}, status=422)
        self.save(interval(1, 1, status="candidate"))
        self.request("/approve", {"confirm": True}, status=422)
        self.save()
        self.approve()
        self.evidence(schema_version="1.3")
        self.blocked()
        self.request(status=422)
        self.evidence(schema_version="1.4")
        (self.dir/"rejection.json").write_text('{"reasons":["terminal"]}')
        self.request(status=422)
        self.blocked()

    def test_partial_promotion_and_failed_storage(self):
        from neuropilot.recorder.storage import StorageError
        self.request()
        original = validator.write_json_atomic
        def fail_promotion(path, data):
            if path.name == "metadata.json" and data["eligible_for_training"]:
                raise StorageError("ENOSPC")
            original(path, data)
        with patch.object(validator, "write_json_atomic", fail_promotion):
            state = self.job(self.request("/approve", {"confirm": True}, status=202), ok=False)
        self.assertTrue(state["recovery"])
        self.assertTrue(json.loads((self.dir/"quality_report.json").read_text())["eligible_for_training"])
        self.blocked()
        self.app = create_app(self.root)
        self.request()
        state = self.job(self.request("/revalidate", {}, status=202))
        self.assertFalse(state["approved"])
        self.approve()
        notes = (self.dir/"annotations.jsonl").read_bytes()
        with patch.object(validator, "write_json_atomic", side_effect=StorageError("ENOSPC")):
            self.save(interval(3, 3), ok=False)
        self.assertEqual(notes, (self.dir/"annotations.jsonl").read_bytes())
        self.blocked()

    def test_suspended_explorer_blocks_cli_and_reader(self):
        from threading import Event
        self.approve()
        entered, release = Event(), Event()
        def wait(directory):
            entered.set()
            release.wait(15)
            return self.validate()
        with patch("neuropilot.explorer.curation_store.validate_session", wait):
            job = self.request("/annotations", dict(intervals=[]), status=202)
            try:
                self.assertTrue(entered.wait(5))
                self.assertEqual(self.request()["job"]["id"], job["id"])
                result = subprocess.run([sys.executable, "-B", str(ROOT/"scripts/record_session.py"),
                                         "validate", str(self.dir)], capture_output=True, timeout=10)
                self.assertEqual(result.returncode, 1)
                self.assertIn("em uso", result.stderr.decode())
                self.blocked()
                self.request("/revalidate", {}, status=409)
            finally:
                release.set()
            self.job(job)

    def test_technical_failure_and_inconsistent_publication(self):
        self.approve()
        path = self.dir/"quality_report.json"
        report = json.loads(path.read_text())
        report["technical_status"] = "rejected"
        path.write_text(json.dumps(report))
        self.blocked()
        self.request()
        self.request("/approve", {"confirm": True}, status=422)
        report["technical_status"] = "approved"
        report["frames"]["training_candidates"] -= 1
        path.write_text(json.dumps(report))
        self.blocked()

    def test_outdated_result_and_audit_failure(self):
        self.request()
        def obsolete(path):
            report = self.validate()
            self.annotate({"start_ns": self.times[1], "end_ns": self.times[3]})
            return report
        with patch("neuropilot.explorer.curation_store.validate_session", obsolete):
            state = self.save(interval(0, 0), ok=False)
        self.assertTrue(state["recovery"])
        self.assertEqual(state["excluded"], 2)
        self.blocked()
        self.job(self.request("/revalidate", {}, status=202))
        with patch("neuropilot.explorer.curation_jobs.audit", side_effect=[None, OSError()]):
            state = self.job(self.request("/approve", {"confirm": True}, status=202), ok=False)
        self.assertTrue(state["recovery"])
        self.blocked()

    def test_rejected_interval_and_adjacent_revisions(self):
        self.request()
        self.save(interval(0, 1), interval(2, 2), interval(1, 2, status="rejected"))
        state = self.approve()
        self.assertEqual(state["excluded"], 3)
        self.assertEqual(list(iter_eligible_frames(self.dir)), list(range(3, len(self.times))))
        self.assertFalse(self.save()["approved"])
        self.blocked()

    def test_backend_process_dies_between_persistence_and_verdict(self):
        self.approve()
        # O processo filho recebe apenas a raiz temporária. _exit simula queda sem finally.
        command = """
import asyncio, httpx, os, sys
from pathlib import Path
from neuropilot.explorer import curation_store
from neuropilot.explorer.app import create_app
curation_store.validate_session = lambda path: os._exit(73)
async def main():
    app = create_app(Path(sys.argv[1]))
    origin = "http://127.0.0.1:8765"
    base = "/api/v1/sessions/t1/curation"
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url=origin) as client:
        token = (await client.get("/api/v1/csrf")).json()["token"]
        res = await client.put(base+"/annotations", json={"intervals":[{"first":2,"last":2,"reason":"reset"}]},
              headers={"Origin":origin, "X-CSRF-Token":token, "If-Match":sys.argv[2]})
        res.raise_for_status()
asyncio.run(main())
"""
        result = subprocess.run([sys.executable, "-B", "-c", command, str(self.root), self.tag],
                                cwd=ROOT/"src", capture_output=True, timeout=15)
        self.assertEqual(result.returncode, 73, result.stderr)
        self.app = create_app(self.root)
        state = self.request()
        self.assertEqual(state["excluded"], 1)
        self.assertTrue(state["recovery"])
        self.blocked()
        restored = self.job(self.request("/revalidate", {}, status=202))
        self.assertFalse(restored["recovery"] or restored["approved"])
        self.blocked()

    def test_stuck_interrupted_session_can_still_be_trashed(self):
        self.request()
        (self.dir/"rejection.json").write_text('{"reasons":["terminal"]}')
        (self.dir/guard.CURATION).touch()
        self.request(status=422)
        preview = self.request(path="/api/v1/management/preview", body=dict(name="t1", action="discard"))
        self.request(path="/api/v1/management/confirm",
                     body={k: preview[k] for k in ("name", "action", "token")})
        self.assertTrue((self.root.parent/".sessions-explorer/trash/t1"/guard.CURATION).is_file())

    def test_snapshot_repeated_passes_and_expiry(self):
        self.request()
        self.save(interval(2, 4), interval(10, 13))
        self.approve()
        wanted = [n for n in range(len(self.times)) if not (2 <= n <= 4 or 10 <= n <= 13)]
        with validator.eligible_frame_snapshot(self.dir) as read:
            self.assertEqual(list(read()), wanted)
            self.assertEqual(list(read()), wanted)
            self.request("/annotations", dict(intervals=[]), status=409)
            still_open = read()
            next(still_open)
        with self.assertRaises(ValidationError):
            next(still_open)
        with self.assertRaises(ValidationError):
            list(read())
        with validator.eligible_frame_snapshot(self.dir) as read:
            (self.dir/"annotations.jsonl").write_text("")
            with self.assertRaises(ValidationError):
                list(read())

    def test_slot_and_finalization_lock(self):
        import tempfile
        from neuropilot.recorder import session
        with tempfile.TemporaryDirectory() as tmp:
            other = Path(tmp)/"sessions"/"t2"
            other.mkdir(parents=True)
            with guard.validation_slot(other), guard.validation_slot(self.dir):
                with self.assertRaises(guard.Busy), guard.validation_slot(self.dir):
                    pass
        publish = session.publish_verdict
        def held(*args, **kwargs):
            with self.assertRaises(guard.Busy), guard.session_lock(self.dir):
                pass
            with self.assertRaises(guard.Busy), guard.validation_slot(self.dir):
                pass
            publish(*args, **kwargs)
        with patch.object(session, "publish_verdict", side_effect=held) as called:
            self.record()
        self.assertTrue(called.called)
        self.assertTrue(self.validate()["technical_status"] == "approved")

    def test_replay_conflicts(self):
        doc = self.request()
        path = "/api/v1/sessions/t1/replay/samples?start=0&revision="
        with guard.session_lock(self.dir):
            self.assertIn("ocupada", self.request(path=path+doc["revision"], status=409)["detail"])
        self.save(interval(2, 3))
        self.assertIn("alterada", self.request(path=path+doc["revision"], status=409)["detail"])
