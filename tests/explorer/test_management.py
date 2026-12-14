import asyncio
import hashlib
import json
from pathlib import Path
import signal
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from neuropilot.explorer.app import create_app
from neuropilot.recorder.lock import LOCK_ENV, busy, recorder_lock
from neuropilot.explorer.recording import monitors, options, preflight, Start

ORIGIN = "http://127.0.0.1:8765"
MODULE = "neuropilot.explorer.recording"
XRANDR = "DP-1 connected primary 1920x1080+1920+0 (normal)\nHDMI-1 disconnected\n"
START = dict(name="another", monitor="DP-1:1920x1080+1920+0", duration=60, countdown=5)


class ManagementTest(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "sessions"
        self.flight = self.root / "flight"
        self.flight.mkdir(parents=True)
        # A trava real não é disputada pelos testes; subprocessos herdam esta variável.
        lock = patch.dict("os.environ", {LOCK_ENV: str(Path(temp.name) / "lock")})
        lock.start()
        self.addCleanup(lock.stop)
        self.meta("rejected")
        (self.flight / "session.mp4").write_bytes(b"abc")
        self.app = create_app(self.root)
        self.home = self.app.state.recorder.storage.home
        self.trash = self.home / "trash/flight"
        self.api = httpx.AsyncClient(transport=httpx.ASGITransport(app=self.app),
                                     base_url=ORIGIN + "/api/v1/")
        self.addAsyncCleanup(self.api.aclose)
        token = (await self.api.get("csrf")).json()["token"]
        self.api.headers.update({"Origin": ORIGIN, "X-CSRF-Token": token})

    def meta(self, status):
        (self.flight / "metadata.json").write_text(json.dumps(dict(session_id="flight", session_status=status)))

    async def preview(self, action="discard"):
        return await self.api.post("management/preview", json=dict(action=action, name="flight"))

    async def confirm(self, preview):
        return await self.api.post("management/confirm", json={k: preview[k] for k in ("action","name","token")})

    async def perform(self, action):
        result = await self.confirm((await self.preview(action)).json())
        self.assertEqual(result.status_code, 200, result.text)

    async def test_full_cycle_preserves_every_file_and_audits(self):
        def hashes(path):
            return {f.name: hashlib.sha256(f.read_bytes()).digest() for f in path.iterdir()}
        before = hashes(self.flight)
        await self.perform("discard")
        self.assertEqual((await self.api.get("sessions")).json(), [])
        self.assertEqual((await self.api.get("trash")).json()[0]["session_id"], "flight")
        self.assertEqual(before, hashes(self.trash))
        await self.perform("restore")
        self.assertEqual(before, hashes(self.flight))
        await self.perform("discard")
        await self.perform("purge")
        self.assertFalse(self.trash.exists())
        log = [json.loads(line) for line in (self.home / "audit.jsonl").read_text().splitlines()]
        self.assertEqual([e["action"] for e in log if e["result"] == "completed"],
                         ["discard", "restore", "discard", "purge"])

    async def test_no_replace_and_replay(self):
        data = (await self.preview()).json()
        await self.perform("discard")
        self.flight.mkdir()
        self.assertEqual((await self.confirm((await self.preview("restore")).json())).status_code, 409)
        self.assertTrue(self.trash.exists())
        data["action"] = "purge"
        self.assertEqual((await self.confirm(data)).status_code, 409)
        self.assertTrue(self.trash.exists())

    async def test_parallel_confirmation(self):
        data = (await self.preview()).json()
        responses = await asyncio.gather(self.confirm(data), self.confirm(data))
        self.assertEqual(sorted(r.status_code for r in responses), [200, 409])

    async def test_changed_and_busy(self):
        data = (await self.preview()).json()
        (self.flight / "extra").write_text("changed")
        self.assertEqual((await self.confirm(data)).status_code, 409)
        for status in ("recording", "processing", "validating", "unknown"):
            self.meta(status)
            self.assertEqual((await self.preview()).status_code, 409)

    async def test_operation_and_audit_failures(self):
        data = (await self.preview()).json()
        with patch("neuropilot.explorer.management.move", side_effect=OSError):
            self.assertEqual((await self.confirm(data)).status_code, 409)
        self.assertTrue(self.flight.exists())
        self.assertIn("failed", (self.home / "audit.jsonl").read_text())
        with patch("neuropilot.explorer.management.audit", side_effect=OSError):
            self.assertEqual((await self.confirm(data)).status_code, 503)
        self.assertTrue(self.flight.exists())

    async def test_reject_paths_links_and_unsafe_trash(self):
        for name in ("..", "../flight", "/tmp/flight", "a\\b"):
            r = await self.api.post("management/preview", json=dict(name=name, action="purge"))
            self.assertEqual(r.status_code, 422)
        (self.flight / "link").symlink_to(self.root.parent)
        self.assertEqual((await self.preview()).status_code, 409)
        self.home.symlink_to(self.root.parent)
        self.assertEqual((await self.preview("purge")).status_code, 409)

    async def test_origin_host_csrf(self):
        for headers in ({"Origin": "null"}, {"Origin": "http://localhost:8765"},
                        {"X-CSRF-Token": ""}, {"Host": "127.0.0.1:8766"},
                        {"Sec-Fetch-Site": "cross-site"}):
            r = await self.api.post("recording/options", json={}, headers=headers)
            self.assertIn(r.status_code, (400,403))
            self.assertNotIn("access-control-allow-origin", r.headers)

    @patch(MODULE + ".subprocess.run")
    def test_monitors_and_preflight(self, run):
        run.return_value = Mock(stdout=XRANDR, returncode=0)
        self.assertEqual(list(monitors()), [START["monitor"]])
        target = preflight(Start(**START), self.root)
        self.assertIn("1920,0,1920,1080", target)
        self.assertIn("check", run.call_args.args[0])
        with patch(MODULE + ".discover_physical_controller", return_value=Mock(path="event0")):
            run.side_effect = [Mock(stdout=XRANDR), Mock(stdout=b"jpeg")]
            setup = options(self.root)
            self.assertTrue(setup["monitors"][0]["image"].startswith("data:image/jpeg"))
            self.assertIn("x11grab", run.call_args.args[0])

    @patch(MODULE + ".subprocess.run")
    async def test_bad_arguments_and_failed_check(self, run):
        for values in ({"name":"../x"}, {"name":"-h"}, {"countdown":-1}, {"duration":True},
                       {"duration":0}, {"duration":"30"}, {"config":"x"}, {"region":"x"}):
            r = await self.api.post("recording/start", json={**START, **values})
            self.assertEqual(r.status_code, 422)
        run.assert_not_called()
        run.return_value = Mock(stdout=XRANDR)
        r = await self.api.post("recording/start", json=dict(START, monitor="DP-2"))
        self.assertEqual(r.status_code, 409)
        run.side_effect = [Mock(stdout=XRANDR), Mock(returncode=1, stdout="[FALHA] disco")]
        self.assertEqual((await self.api.post("recording/start", json=START)).status_code, 409)
        self.assertIsNone(self.app.state.recorder.process)

    @patch("neuropilot.explorer.app.preflight", return_value=[])
    @patch(MODULE + ".subprocess.Popen")
    async def test_lifecycle_exclusive_stop_and_refresh(self, popen, check):
        proc = popen.return_value
        proc.poll.return_value = None
        response = await self.api.post("recording/start", json=START)
        self.assertEqual(response.json()["state"], "countdown")
        self.assertFalse(popen.call_args.kwargs.get("shell"))
        self.assertIn("--duration", popen.call_args.args[0])
        self.assertEqual((await self.api.post("recording/start", json=START)).status_code,409)
        stale = await self.api.post("recording/stop", json={"job": "a"*32})
        self.assertEqual(stale.status_code, 409)
        proc.send_signal.assert_not_called()
        path = self.root / START["name"]
        path.mkdir()
        for state in ("recording", "processing", "validating", "interrupted"):
            (path / "metadata.json").write_text(json.dumps(dict(session_status=state)))
            if state == "interrupted":
                proc.poll.return_value = 5
            self.assertEqual((await self.api.get("recording")).json()["state"], state)
            stopped = await self.api.post("recording/stop", json={"job": response.json()["job"]})
            self.assertEqual(stopped.status_code, 200)
        proc.send_signal.assert_called_once_with(signal.SIGUSR1)
        self.assertFalse((await self.api.get("recording")).json()["active"])

    @patch("neuropilot.explorer.app.preflight", return_value=[])
    async def test_manual_and_unexpected_exit(self, check):
        def launch(args, **kwargs):
            file = args[args.index("--config")+1]
            self.assertIsNone(json.loads(Path(file).read_text())["duration_s"])
            return Mock(poll=Mock(return_value=-9))
        with patch(MODULE + ".subprocess.Popen", side_effect=launch):
            result = await self.api.post("recording/start", json=dict(START, duration=None))
        self.assertEqual(result.json()["state"], "failed")

    @patch("neuropilot.explorer.app.preflight", return_value=[])
    @patch(MODULE + ".subprocess.Popen")
    async def test_failed_launch_releases_lease_and_shutdown_waits(self, popen, check):
        proc = Mock(poll=Mock(return_value=None))
        popen.side_effect = [OSError(), proc]
        async with self.app.router.lifespan_context(self.app):
            self.assertEqual((await self.api.post("recording/start", json=START)).status_code,503)
            self.assertEqual((await self.api.post("recording/start", json=START)).status_code,200)
        proc.send_signal.assert_called_once_with(signal.SIGINT)
        proc.wait.assert_called_once()

    @patch("neuropilot.explorer.app.preflight")
    async def test_real_subprocess_cancel_in_countdown(self, check):
        # Sem mock de Popen: argumentos, memfd da duração manual e SIGINT reais.
        # A região só é usada após a contagem; nada é capturado.
        check.return_value = ["--region", "0,0,64,64", "--output-dir", str(self.root)]
        for duration in (60, None):
            r = await self.api.post("recording/start", json=dict(START, duration=duration, countdown=300))
            process = self.app.state.recorder.process
            self.addCleanup(process.kill)
            await asyncio.sleep(1)
            self.assertIsNone(process.poll(), "recorder recusou os argumentos do Explorer")
            await self.api.post("recording/stop", json={"job": r.json()["job"]})
            await asyncio.to_thread(process.wait, 15)
            self.assertEqual((await self.api.get("recording")).json()["state"], "cancelled")
            self.assertFalse((self.root / START["name"]).exists())

    def cli(self, name):
        script = Path(__file__).resolve().parents[2] / "scripts/record_session.py"
        process = subprocess.Popen(
            [sys.executable, "-B", "-u", str(script), "record", "--name", name, "--countdown", "300",
             "--region", "0,0,64,64", "--output-dir", str(self.root)],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

        def end():
            process.kill()
            process.communicate()
        self.addCleanup(end)
        return process

    def test_cli_excludes_cli_and_kernel_releases_lock(self):
        first = self.cli("first")
        self.assertIn("Gravação em", first.stdout.readline())
        second = self.cli("second")
        _, error = second.communicate(timeout=15)
        self.assertEqual(second.returncode, 1)
        self.assertIn("Já existe uma gravação em andamento (first)", error)
        first.kill()  # encerramento inesperado
        first.wait()
        self.assertIsNone(busy())
        self.assertIn("Gravação em", self.cli("third").stdout.readline())

    def test_sigusr1_in_countdown_records_nothing(self):
        process = self.cli("early")
        process.stdout.readline()
        process.send_signal(signal.SIGUSR1)
        output, error = process.communicate(timeout=15)
        self.assertEqual(process.returncode, 5)
        self.assertNotIn("Traceback", error)
        self.assertFalse((self.root / "early").exists())

    @patch("neuropilot.explorer.app.preflight")
    async def test_dashboard_excludes_cli_and_dashboard(self, check):
        check.return_value = ["--region", "0,0,64,64", "--output-dir", str(self.root)]
        external = self.cli("external")
        external.stdout.readline()
        r = await self.api.post("recording/start", json=dict(START, countdown=300))
        self.assertEqual(r.status_code, 409)
        self.assertIn("external", r.json()["detail"])
        external.kill()
        external.wait()
        # Metadados antigos em "recording" não são uma trava.
        self.meta("recording")
        r = await self.api.post("recording/start", json=dict(START, countdown=300))
        self.assertEqual(r.status_code, 200, r.text)
        self.addCleanup(self.app.state.recorder.process.wait, 15)
        self.addCleanup(self.app.state.recorder.process.kill)
        for _ in range(100):
            if busy():
                break
            await asyncio.sleep(0.05)
        _, error = self.cli("late").communicate(timeout=15)
        self.assertIn("Já existe uma gravação em andamento (another)", error)
        other = create_app(self.root)
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=other),
                                     base_url=ORIGIN + "/api/v1/") as api:
            token = (await api.get("csrf")).json()["token"]
            r = await api.post("recording/start", json=START,
                               headers={"Origin": ORIGIN, "X-CSRF-Token": token})
            self.assertEqual(r.status_code, 409)

    @patch("neuropilot.explorer.app.preflight")
    async def test_recorder_error_reaches_dashboard_and_early_cancel_is_clean(self, check):
        check.return_value = ["--region", "invalida", "--output-dir", str(self.root)]
        await self.api.post("recording/start", json=dict(START, countdown=0))
        await asyncio.to_thread(self.app.state.recorder.process.wait, 15)
        data = (await self.api.get("recording")).json()
        self.assertEqual(data["state"], "failed")
        self.assertIn("--region deve ser", data["reasons"][0])
        check.return_value = ["--region", "0,0,64,64", "--output-dir", str(self.root)]
        r = await self.api.post("recording/start", json=dict(START, countdown=300))
        await asyncio.sleep(0.1)  # ainda importando o recorder
        await self.api.post("recording/stop", json={"job": r.json()["job"]})
        await asyncio.to_thread(self.app.state.recorder.process.wait, 15)
        self.assertEqual((await self.api.get("recording")).json()["state"], "cancelled")

    def test_server_shutdown_stays_an_interruption(self):
        recorder = self.app.state.recorder
        recorder.process, recorder.name = Mock(poll=Mock(return_value=None)), "flight"
        self.meta("recording")
        recorder.stop(normal=False)
        recorder.process.send_signal.assert_called_once_with(signal.SIGINT)

    async def test_purge_rejects_swapped_artifact(self):
        await self.perform("discard")
        preview = (await self.preview("purge")).json()
        external = self.root.parent / "external"
        external.write_text("preservar")
        (self.trash / "session.mp4").unlink()
        (self.trash / "session.mp4").symlink_to(external)
        self.assertEqual((await self.confirm(preview)).status_code, 409)
        self.assertEqual(external.read_text(), "preservar")
