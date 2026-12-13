"""Integração do I4-C com controle e vídeo simulados; nenhum hardware, tela ou simulador."""

from __future__ import annotations

from collections import namedtuple
import contextlib
from dataclasses import replace
import errno
import functools
import io
import json
import logging
import math
import os
from pathlib import Path
import shutil
import signal
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

from evdev import ecodes

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from neuropilot.recorder import cli, config as config_module, session as session_module
from neuropilot.recorder.config import (
    ControllerConfig, RecorderConfig, SessionPaths, SessionState, StorageConfig, ValidationConfig,
    WindowRegion,
)
from neuropilot.recorder.controller import ControllerShutdownError, PhysicalControllerRecorder
from neuropilot.recorder.session import RecordingSession, SessionError, SessionOutcome
from neuropilot.recorder.storage import (
    ACTIONS_SCHEMA, DATASET_SCHEMA, FEEDBACK_SCHEMA, FRAMES_SCHEMA, GIB,
    ActionJournal, StorageError, iter_rows,
)
from neuropilot.recorder.sync import RawVideoFrame
from neuropilot.recorder.video import VideoCapture, VideoResult
from test_controller_recorder import FakeInputDevice, make_ev

Usage = namedtuple("Usage", "total used free")
REGION = WindowRegion(x=0, y=0, width=640, height=480)
FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
# Escalonamento das threads do teste não é o que se mede aqui; os critérios são do test_i4d.
CONTROL_LENIENT = dict(
    min_snapshot_hz=0.0, max_jitter_p95_ms=1e6, max_jitter_p99_ms=1e6,
    max_missed_deadlines_pct=100.0, max_latency_p95_ms=1e6, max_latency_p99_ms=1e6,
)
LENIENT = dict(
    min_effective_fps=0.0, max_interval_p95_ms=1e6, max_interval_p99_ms=1e6,
    max_frame_gap_ms=1e6, min_window_fps=0.0, **CONTROL_LENIENT,
)
# Produção recusa afrouxar limites; só os testes de orquestração abrem essa exceção, por patch.
RELAXED_BOUNDS = {
    name: (0.0, math.inf) for name in config_module.PRODUCTION_BOUNDS if name != "local_window_s"
}


def setUpModule() -> None:
    logging.disable(logging.CRITICAL)


def tearDownModule() -> None:
    logging.disable(logging.NOTSET)


def event(ev_type: int, code: int, value: int):
    return make_ev(time.monotonic_ns(), ev_type, code, value)


def axis_batch(value: int = 1000) -> list:
    return [event(ecodes.EV_ABS, ecodes.ABS_X, value), event(ecodes.EV_SYN, ecodes.SYN_REPORT, 0)]


class Device(FakeInputDevice):
    def __init__(self, ff: bool = True) -> None:
        super().__init__()
        self.ff = ff

    def capabilities(self, verbose: bool = False, absinfo: bool = True) -> dict:
        caps = super().capabilities(verbose, absinfo)
        if self.ff:
            caps[ecodes.EV_FF] = [ecodes.FF_RUMBLE, ecodes.FF_GAIN]
        return caps

    def push(self, *batches) -> None:
        self._batches.extend(batches)

    def settle(self) -> None:
        deadline = time.monotonic() + 2
        while self._batches and time.monotonic() < deadline:
            time.sleep(0.002)
        time.sleep(0.02)


class Capture:
    """Vídeo simulado: ~100 frames/s com o instante REALTIME de cada um."""

    def __init__(self, paths, *, hooks=None, die_after=None, stop_hook=None) -> None:
        self.paths, self.hooks = paths, hooks or {}
        self.die_after, self.stop_hook = die_after, stop_hook
        self.times: list[int] = []
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self.paths.video.write_bytes(b"fake")
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.wait(0.01):
            self.times.append(time.time_ns())
            hook = self.hooks.get(len(self.times))
            if hook:
                hook()
            if len(self.times) == self.die_after:
                return

    @property
    def frames_logged(self) -> int:
        return len(self.times)

    @property
    def running(self) -> bool:
        return self._thread.is_alive()

    def stop(self) -> VideoResult:
        died = not self.running and not self._stop.is_set()
        self._stop.set()
        self._thread.join(2)
        # A captura real sempre deixa este registro; o contrato o exige.
        self.paths.showinfo_raw.write_text("".join(f'{{"n": {i}}}\n' for i in range(len(self.times))))
        if self.stop_hook:
            self.stop_hook()
        return VideoResult(1 if died else 0, "already_exited" if died else "q", len(self.times), 0, None)


class Source:
    def __init__(self, capture_ref: list, session_id: str) -> None:
        self.ref, self.session_id = capture_ref, session_id
        self.max_pts_error_ns = 0

    def iter_raw_frames(self, _paths):
        times = self.ref[0].times
        for index, real_ns in enumerate(times):
            yield RawVideoFrame(
                session_id=self.session_id, frame_id=index, source_pts_raw=real_ns // 1000,
                pts_raw=(real_ns - times[0]) // 1000,
            )


class SessionTestCase(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.device = Device()
        self.threads = threading.active_count()
        patcher = mock.patch.dict(config_module.PRODUCTION_BOUNDS, RELAXED_BOUNDS)
        patcher.start()
        self.addCleanup(patcher.stop)

    def config(self, *, duration=0.4, **controller) -> RecorderConfig:
        return RecorderConfig(
            session_id="t1", duration_s=duration,
            controller=ControllerConfig(**controller),
            storage=StorageConfig(sessions_root=str(self.root)),
            validation=ValidationConfig(**LENIENT),
        )

    def controller(self, config, cls=PhysicalControllerRecorder):
        return cls(
            config, device_paths_fn=lambda: [self.device.path],
            open_device_fn=lambda _path: self.device,
            ioctl_fn=lambda *_args: 0, use_selector=False,
        )

    def session(self, *, config=None, capture=None, free=100 * GIB, controller_cls=PhysicalControllerRecorder,
                **kwargs) -> RecordingSession:
        self.captures: list = []

        def capture_factory(paths):
            self.captures.append(Capture(paths, **(capture or {})))
            return self.captures[-1]

        usage = free if callable(free) else (lambda _path: Usage(0, 0, free))
        kwargs.setdefault("capture_factory", capture_factory)
        kwargs.setdefault("frame_source_factory", lambda sid, **_kw: Source(self.captures, sid))
        return RecordingSession(
            config or self.config(), REGION, usage_fn=usage, poll_interval_s=0.01,
            controller_factory=lambda cfg: self.controller(cfg, controller_cls), **kwargs,
        )

    def rows(self, name: str, schema) -> list[dict]:
        return list(iter_rows(self.root / "t1" / name, schema))

    def json(self, name: str) -> dict:
        return json.loads((self.root / "t1" / name).read_text(encoding="utf-8"))

    def assert_outcome(self, outcome, state: SessionState, *reasons: str) -> None:
        self.assertEqual(outcome.state, state, outcome.rejection_reasons)
        for reason in reasons:
            self.assertTrue(
                any(r.startswith(reason) for r in outcome.rejection_reasons),
                (reason, outcome.rejection_reasons),
            )
        metadata = self.json("metadata.json")
        self.assertEqual(metadata["session_status"], state.value)
        self.assertFalse(metadata["eligible_for_training"])
        self.assertEqual(metadata["rejection_reasons"], list(outcome.rejection_reasons))


class CycleTest(SessionTestCase):
    def events(self) -> dict:
        return {
            5: lambda: self.device.push(axis_batch(2000)),
            8: lambda: self.device.push(
                [event(ecodes.EV_FF, 3, 1), event(ecodes.EV_SYN, ecodes.SYN_REPORT, 0)],
                [event(ecodes.EV_FF, ecodes.FF_GAIN, 40000)],
                [event(ecodes.EV_FF_STATUS, 3, 0)],
            ),
            12: lambda: self.device.push(axis_batch(3000)),
        }

    def test_full_cycle_publishes_all_artifacts_without_eligibility(self) -> None:
        states: list[str] = []
        real = session_module.write_json_atomic

        def spy(path, data):
            if path.name == "metadata.json":
                states.append(data["session_status"])
                self.assertFalse(data["eligible_for_training"])
            real(path, data)

        with mock.patch.object(session_module, "write_json_atomic", spy), \
                mock.patch("neuropilot.recorder.storage.write_json_atomic", spy):
            outcome = self.session(
                config=self.config(duration=1.5), capture={"hooks": self.events()}
            ).run()

        self.assert_outcome(outcome, SessionState.COMPLETED, "semantic_review_pending")
        self.assertEqual(outcome.rejection_reasons, ("semantic_review_pending",))
        self.assertEqual(outcome.stop_reason, "duration_reached")
        self.assertEqual(states[:3], ["recording", "processing", "validating"])

        actions = self.rows("actions.parquet", ACTIONS_SCHEMA)
        self.assertEqual([a["action_id"] for a in actions], list(range(len(actions))))
        self.assertNotIn(ecodes.EV_FF, {a["event_type"] for a in actions})
        journal = (self.root / "t1" / "actions.jsonl").read_text().splitlines()
        self.assertEqual([json.loads(line)["action_id"] for line in journal], list(range(len(actions))))

        feedback = self.rows("feedback.parquet", FEEDBACK_SCHEMA)
        self.assertEqual(
            [(f["feedback_id"], f["event_type"], f["event_code"], f["event_value"], f["effect_id"])
             for f in feedback],
            [(0, ecodes.EV_FF, 3, 1, 3), (1, ecodes.EV_FF, ecodes.FF_GAIN, 40000, None),
             (2, ecodes.EV_FF_STATUS, 3, 0, 3)],
        )
        frames = self.rows("frames.parquet", FRAMES_SCHEMA)
        dataset = self.rows("dataset.parquet", DATASET_SCHEMA)
        self.assertEqual(len(frames), len(self.captures[0].times))
        self.assertEqual(len(dataset), len(frames))
        self.assertTrue(any(row["valid"] for row in dataset))
        quality = self.json("quality_report.json")
        self.assertFalse(quality["provisional"])
        self.assertEqual(quality["technical_status"], "approved")
        self.assertTrue(quality["synchronization"]["consumed_fully"])
        self.assertEqual(quality["video"]["frames"], len(frames))
        self.assertIsNotNone(quality["video"]["effective_fps"])
        self.assertEqual(self.json("metadata.json")["force_feedback"]["status"], "captured_events")
        self.assertGreaterEqual(len((self.root / "t1" / "clock_samples.jsonl").read_text().splitlines()), 2)
        self.assertEqual(list((self.root / "t1").glob(".*.tmp")), [])
        self.assertTrue(self.device.closed)
        self.assertFalse(self.device.grab_called)
        self.assertEqual(threading.active_count(), self.threads)
        with self.assertRaises(SessionError):
            self.session().run()

    def test_feedback_unavailable_and_without_events(self) -> None:
        for ff, expected in ((True, "available_no_events"), (False, "unavailable")):
            with self.subTest(expected):
                shutil.rmtree(self.root / "t1", ignore_errors=True)
                self.device = Device(ff=ff)
                self.assert_outcome(self.session().run(), SessionState.COMPLETED)
                self.assertEqual(self.json("metadata.json")["force_feedback"]["status"], expected)
                self.assertEqual(self.rows("feedback.parquet", FEEDBACK_SCHEMA), [])

    def test_feedback_losses_do_not_reject_the_session(self) -> None:
        outcome = self.session(
            config=self.config(feedback_queue_maxsize=1),
            capture={"hooks": {5: lambda: self.device.push(
                [event(ecodes.EV_FF, 0, 1), event(ecodes.EV_FF, 0, 0)])}},
        ).run()
        self.assert_outcome(outcome, SessionState.COMPLETED)
        ff = self.json("metadata.json")["force_feedback"]
        self.assertEqual((ff["status"], ff["events_lost"]), ("compromised", 1))

    def test_feedback_write_failure_is_isolated(self) -> None:
        with mock.patch.object(
            session_module, "feedback_record_from_event", side_effect=StorageError("x")
        ):
            outcome = self.session(capture={"hooks": self.events()}).run()
        self.assert_outcome(outcome, SessionState.COMPLETED)
        self.assertEqual(self.json("metadata.json")["force_feedback"]["status"], "compromised")


class FailureTest(SessionTestCase):
    def disconnect(self) -> None:
        self.device.push(OSError(errno.ENODEV, "gone"))

    def test_disconnect_during_recording(self) -> None:
        outcome = self.session(config=self.config(duration=5), capture={"hooks": {10: self.disconnect}}).run()
        self.assert_outcome(outcome, SessionState.FAILED, "controller_disconnected")
        self.assertEqual(outcome.stop_reason, "controller_stopped")

    def test_disconnect_after_last_frame(self) -> None:
        def after_video() -> None:
            self.disconnect()
            self.device.settle()

        outcome = self.session(capture={"stop_hook": after_video}).run()
        self.assert_outcome(outcome, SessionState.FAILED, "controller_disconnected")
        self.assertEqual(outcome.stop_reason, "duration_reached")

    def test_producer_death(self) -> None:
        def kill() -> None:
            self.device.read = mock.Mock(side_effect=RuntimeError("boom"))

        outcome = self.session(config=self.config(duration=5), capture={"hooks": {10: kill}}).run()
        self.assert_outcome(outcome, SessionState.FAILED, "controller_producer_failed")

    def test_critical_record_after_last_frame_is_drained(self) -> None:
        def after_video() -> None:
            self.device.push([event(ecodes.EV_SYN, ecodes.SYN_DROPPED, 0)])
            self.device.settle()

        outcome = self.session(capture={"stop_hook": after_video}).run()
        self.assert_outcome(outcome, SessionState.REJECTED, "capture_syn_dropped")
        subtypes = [a["record_subtype"] for a in self.rows("actions.parquet", ACTIONS_SCHEMA)]
        self.assertIn("syn_dropped", subtypes)

    def test_syn_dropped_ends_and_rejects(self) -> None:
        hooks = {10: lambda: self.device.push([event(ecodes.EV_SYN, ecodes.SYN_DROPPED, 0)])}
        outcome = self.session(config=self.config(duration=5), capture={"hooks": hooks}).run()
        self.assert_outcome(outcome, SessionState.REJECTED, "capture_syn_dropped")
        self.assertEqual(outcome.stop_reason, "integrity_loss")

    def test_queue_overflow_rejects(self) -> None:
        burst = [event(ecodes.EV_KEY, ecodes.BTN_SOUTH, i % 2) for i in range(200)]
        burst.append(event(ecodes.EV_SYN, ecodes.SYN_REPORT, 0))
        outcome = self.session(
            config=self.config(duration=5, queue_maxsize=50),
            capture={"hooks": {10: lambda: self.device.push(burst)}},
        ).run()
        self.assert_outcome(outcome, SessionState.REJECTED, "capture_queue_overflow")

    def test_video_process_death(self) -> None:
        outcome = self.session(config=self.config(duration=5), capture={"die_after": 10}).run()
        self.assert_outcome(outcome, SessionState.FAILED, "video_capture_exited", "video_capture_failed")

    def test_video_stall_and_start_failure(self) -> None:
        stalled = self.session(
            config=self.config(duration=5), video_stall_timeout_s=0.1,
            capture={"hooks": {3: lambda: time.sleep(0.5)}},
        ).run()
        self.assert_outcome(stalled, SessionState.FAILED, "video_stalled")
        shutil.rmtree(self.root / "t1")
        failed = self.session(capture_factory=mock.Mock(side_effect=OSError("no ffmpeg"))).run()
        self.assert_outcome(failed, SessionState.FAILED, "unexpected_error", "processing_skipped")

    def test_action_write_failure(self) -> None:
        real = ActionJournal.write_batch
        calls = []

        def failing(journal, records):
            calls.append(1)
            if len(calls) == 3:
                raise StorageError("disco cheio")
            real(journal, records)

        with mock.patch.object(ActionJournal, "write_batch", failing):
            outcome = self.session(config=self.config(duration=5)).run()
        self.assert_outcome(outcome, SessionState.FAILED, "storage_failure")

    def test_processing_failure_publishes_no_dataset(self) -> None:
        outcome = self.session(
            frame_source_factory=mock.Mock(side_effect=RuntimeError("ffprobe"))
        ).run()
        self.assert_outcome(outcome, SessionState.FAILED, "processing_failed")
        self.assertFalse((self.root / "t1" / "dataset.parquet").exists())
        self.assertTrue((self.root / "t1" / "actions.parquet").exists())

    def test_shutdown_timeout_with_successful_retry(self) -> None:
        class SlowStop(PhysicalControllerRecorder):
            calls = 0

            def stop(self, timeout: float = 3.0) -> None:
                type(self).calls += 1
                if type(self).calls == 1:
                    raise ControllerShutdownError("lento")
                super().stop(timeout)

        outcome = self.session(controller_cls=SlowStop).run()
        self.assert_outcome(outcome, SessionState.FAILED, "controller_shutdown_timeout")
        self.assertTrue(self.device.closed)

    def test_unconfirmed_shutdown_keeps_device_open(self) -> None:
        created: list = []

        class Stuck(PhysicalControllerRecorder):
            def stop(self, timeout: float = 3.0) -> None:
                if self not in created:
                    created.append(self)
                raise ControllerShutdownError("preso")

        outcome = self.session(controller_cls=Stuck).run()
        self.assert_outcome(outcome, SessionState.FAILED, "controller_shutdown_timeout", "processing_skipped")
        self.assertIsNotNone(created[0]._device)
        created[0].__class__ = PhysicalControllerRecorder
        created[0].close()  # limpeza do teste

    def test_insufficient_disk_creates_nothing(self) -> None:
        with self.assertRaises(SessionError):
            self.session(free=9 * GIB).run()
        self.assertFalse((self.root / "t1").exists())

    def test_disk_low_during_recording(self) -> None:
        def free(_path):
            recording = bool(self.captures) and self.captures[0].frames_logged > 0
            return Usage(0, 0, (4 if recording else 100) * GIB)

        outcome = self.session(config=self.config(duration=5), free=free).run()
        self.assert_outcome(outcome, SessionState.INTERRUPTED, "disk_space_low")

    def test_controlled_interruption(self) -> None:
        recording = self.session(config=self.config(duration=None))
        timer = threading.Timer(0.3, recording.request_stop, ("sigterm",))
        timer.start()
        self.addCleanup(timer.cancel)
        outcome = recording.run()
        self.assert_outcome(outcome, SessionState.INTERRUPTED, "interrupted_by_sigterm")
        self.assertTrue(self.rows("dataset.parquet", DATASET_SCHEMA))


class JournalTest(unittest.TestCase):
    def test_preserves_integers_and_nulls_and_refuses_overwrite(self) -> None:
        from dataclasses import dataclass

        @dataclass
        class Row:
            big: int
            missing: int | None

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "actions.jsonl"
            journal = ActionJournal(path)
            journal.write_batch([Row(2**63 - 1, None)])
            self.assertEqual(json.loads(path.read_text()), {"big": 2**63 - 1, "missing": None})
            journal.close()
            with self.assertRaises(StorageError):
                ActionJournal(path)


@unittest.skipUnless(FFMPEG, "ffmpeg/ffprobe ausentes")
class RealPipelineTest(SessionTestCase):
    def test_session_with_ffmpeg_synthetic_source(self) -> None:
        def capture_factory(paths):
            command = [
                "ffmpeg", "-y", "-hide_banner", "-re", "-f", "lavfi", "-i", "testsrc=size=64x64:rate=30",
                # RTCTIME: instante real de cada frame, como no x11grab (-re adianta o PTS nominal).
                "-copyts", "-vf", "settb=1/1000000,setpts=RTCTIME,showinfo,setpts=PTS-STARTPTS",
                "-c:v", "libx264", "-bf", "0", "-pix_fmt", "yuv420p", "-fps_mode", "passthrough",
                "-enc_time_base", "1/1000000", "-video_track_timescale", "1000000",
                "-movflags", "+frag_keyframe+empty_moov+default_base_moof", str(paths.video),
            ]
            return VideoCapture(command, showinfo_path=paths.showinfo_raw,
                                log_path=paths.recorder_log, output_path=paths.video)

        from neuropilot.recorder.video import VideoFrameSource

        outcome = self.session(
            config=self.config(duration=1.0), capture_factory=capture_factory,
            frame_source_factory=VideoFrameSource,
        ).run()
        self.assert_outcome(outcome, SessionState.COMPLETED)
        self.assertGreater(len(self.rows("frames.parquet", FRAMES_SCHEMA)), 10)


class CliTest(SessionTestCase):
    def call(self, *argv: str) -> tuple[int, str]:
        out = io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            code = cli.main(list(argv))
        return code, out.getvalue()

    def test_config_rejects_unknown_keys(self) -> None:
        path = self.root / "c.json"
        path.write_text('{"video": {"fps": 30}}')
        self.assertEqual(self.call("devices", "--config", str(path))[0], 1)
        path.write_text('{"typo": 1}')
        self.assertIn("desconhecidas", self.call("devices", "--config", str(path))[1])
        self.assertEqual(cli.load_config(cli.DEFAULT_CONFIG)[0].video.target_fps, 60)

    def test_devices_and_check(self) -> None:
        found = mock.Mock(path="/dev/input/event99", to_metadata_dict=lambda: {"name": "fake"})
        with mock.patch.object(cli, "discover_physical_controller", return_value=found):
            self.assertIn("fake", self.call("devices")[1])
            code, text = self.call("check", "--region", "0,0,64,64", "--output-dir", str(self.root))
        self.assertIn("região: 64x64", text)
        self.assertIn("controle: /dev/input/event99", text)

    def test_validate_and_report(self) -> None:
        self.session(config=self.config(duration=1.5), capture={"hooks": {
            5: lambda: self.device.push(axis_batch(2000))}}).run()
        fake = functools.partial(
            cli.validate_session,
            frame_source_factory=lambda sid, **_kw: Source(self.captures, sid))
        with mock.patch.object(cli, "validate_session", fake):
            code, text = self.call("validate", str(self.root / "t1"))
        self.assertEqual(code, 6, text)
        self.assertIn("technical_status: approved", text)
        code, text = self.call("report", str(self.root / "t1"))
        self.assertEqual(code, 0, text)
        self.assertIn("session_status: completed", text)
        self.assertEqual(self.call("validate", str(self.root / "vazio"))[0], 1)

    def test_record_handles_sigint_and_maps_exit_code(self) -> None:
        seen = {}

        class Fake:
            def __init__(self, config, region) -> None:
                seen["config"] = config

            def request_stop(self, name: str) -> None:
                seen["signal"] = name

            def run(self) -> SessionOutcome:
                os.kill(os.getpid(), signal.SIGINT)
                time.sleep(0.05)
                return SessionOutcome(SessionState.INTERRUPTED, Path("x"), "signal", ("a",))

        previous = signal.getsignal(signal.SIGINT)
        with mock.patch.object(cli, "RecordingSession", Fake):
            code, _ = self.call(
                "record", "--name", "n1", "--duration", "2", "--countdown", "0",
                "--region", "0,0,64,64", "--output-dir", str(self.root),
            )
        self.assertEqual((code, seen["signal"]), (5, "sigint"))
        self.assertEqual((seen["config"].session_id, seen["config"].duration_s), ("n1", 2.0))
        self.assertIs(signal.getsignal(signal.SIGINT), previous)


if __name__ == "__main__":
    unittest.main()
