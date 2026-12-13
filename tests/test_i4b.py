"""Testes do I4-B com dados sintéticos; nenhuma captura de tela, simulador ou controle."""

from __future__ import annotations

from dataclasses import fields, replace
import json
from pathlib import Path
import shutil
import sys
import tempfile
import threading
import unittest
from unittest import mock

from evdev import ecodes

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from neuropilot.recorder import storage
from neuropilot.recorder.config import SessionPaths, StorageConfig, VideoConfig, WindowRegion
from neuropilot.recorder.controller import ActionRecord
from neuropilot.recorder.storage import (
    ACTIONS_SCHEMA,
    DATASET_SCHEMA,
    FEEDBACK_SCHEMA,
    FRAMES_SCHEMA,
    FeedbackRecord,
    JsonlClockSink,
    ParquetBatchWriter,
    StorageError,
    feedback_record_from_event,
    feedback_summary,
    iter_clock_samples,
    iter_rows,
)
from neuropilot.recorder.sync import (
    ClockMapper,
    FrameRecord,
    RawVideoFrame,
    SynchronizedSample,
    build_frame_records,
    synchronize_stream,
)
from neuropilot.recorder.video import (
    ClockSampler,
    FrameCorrespondenceError,
    VideoCapture,
    VideoCaptureError,
    VideoFrameSource,
    build_ffmpeg_command,
)
from neuropilot.recorder.window import WindowDiscoveryError, resolve_region
from test_controller_recorder import make_ev
from test_i4a import MONO0, OFF, S, make_recorder, pair

BIG = 2**53 + 1
HAS_FFMPEG = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))


class TempDirTest(unittest.TestCase):
    def setUp(self) -> None:
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.dir = Path(directory.name)


def feedback(index: int, **changes) -> FeedbackRecord:
    base = FeedbackRecord("s1", index, BIG + index, BIG + index + 1, ecodes.EV_FF, 0, 1, 0)
    return replace(base, **changes)


class SchemaTest(TempDirTest):
    def test_schemas_match_record_types(self) -> None:
        for schema, record in (
            (FRAMES_SCHEMA, FrameRecord),
            (ACTIONS_SCHEMA, ActionRecord),
            (DATASET_SCHEMA, SynchronizedSample),
            (FEEDBACK_SCHEMA, FeedbackRecord),
        ):
            with self.subTest(record.__name__):
                self.assertEqual(set(schema.names), {f.name for f in fields(record)})

    def test_real_records_round_trip_with_nulls(self) -> None:
        rec, _clock = make_recorder()
        actions = rec.drain_records()
        frames = list(build_frame_records([
            RawVideoFrame("s1", 0, source_pts_raw=(MONO0 - S) // 1000, source_clock="CLOCK_MONOTONIC")
        ]))
        samples = list(synchronize_stream(frames, actions))  # frame antes do estado: alvos nulos
        self.assertFalse(samples[0].valid)
        for name, schema, records in (
            ("frames", FRAMES_SCHEMA, frames),
            ("actions", ACTIONS_SCHEMA, actions),
            ("dataset", DATASET_SCHEMA, samples),
        ):
            with self.subTest(name):
                path = self.dir / f"{name}.parquet"
                with ParquetBatchWriter(path, schema) as writer:
                    for record in records:
                        writer.add(record)
                rows = list(iter_rows(path, schema))
                self.assertEqual(len(rows), len(records))
                self.assertEqual(rows[0]["session_id"], records[0].session_id)
        row = next(iter_rows(self.dir / "dataset.parquet", DATASET_SCHEMA))
        self.assertEqual([row[a] for a in ("throttle", "yaw", "pitch", "roll")], [None] * 4)

    def test_incremental_batches_bounded_and_int64_exact(self) -> None:
        path = self.dir / "feedback.parquet"
        writer = ParquetBatchWriter(path, FEEDBACK_SCHEMA, batch_size=100)
        for index in range(1005):
            writer.add(feedback(index, effect_id=None if index % 2 else 0))
            self.assertLess(writer.buffered, 100)
        self.assertFalse(path.exists())  # nada publicado antes do close
        writer.add(feedback(1005, feedback_timestamp_ns=2**63 - 1))
        writer.close()
        rows = iter_rows(path, FEEDBACK_SCHEMA, batch_size=7)
        first = next(rows)
        self.assertEqual(first["feedback_timestamp_ns"], BIG)
        rest = list(rows)
        self.assertEqual(rest[-1]["feedback_timestamp_ns"], 2**63 - 1)
        self.assertIsNone(rest[0]["effect_id"])
        self.assertEqual(storage.pq.ParquetFile(path).num_row_groups, 11)

    def test_invalid_values_abort_without_publishing(self) -> None:
        for changes in (
            {"feedback_timestamp_ns": 1.0},
            {"feedback_timestamp_ns": 2**63},
            {"event_value": True},
            {"event_value": 2**31},
            {"received_ns": None},
        ):
            with self.subTest(changes):
                path = self.dir / "bad.parquet"
                writer = ParquetBatchWriter(path, FEEDBACK_SCHEMA)
                with self.assertRaises(StorageError):
                    writer.add(feedback(0, **changes))
                with self.assertRaises(StorageError):
                    writer.close()
                self.assertEqual(list(self.dir.iterdir()), [])

    def test_write_failure_and_existing_file(self) -> None:
        path = self.dir / "feedback.parquet"
        writer = ParquetBatchWriter(path, FEEDBACK_SCHEMA, batch_size=1)
        with mock.patch.object(writer._writer, "write_table", side_effect=OSError(28, "disco cheio")):
            with self.assertRaises(StorageError):
                writer.add(feedback(0))
        self.assertEqual(list(self.dir.iterdir()), [])
        path.write_bytes(b"x")
        with self.assertRaises(StorageError):
            ParquetBatchWriter(path, FEEDBACK_SCHEMA)
        with self.assertRaises(StorageError):
            list(iter_rows(path, FEEDBACK_SCHEMA))

    def test_json_atomic_and_free_space(self) -> None:
        target = self.dir / "metadata.json"
        storage.write_json_atomic(target, {"a": BIG})
        with self.assertRaises(StorageError):
            storage.write_json_atomic(target, {"a": float("nan")})
        self.assertEqual(json.loads(target.read_text()), {"a": BIG})
        usage = lambda _p: mock.Mock(free=7 * storage.GIB)
        config = StorageConfig()
        self.assertFalse(storage.has_free_space(self.dir, config, starting=True, usage_fn=usage))
        self.assertTrue(storage.has_free_space(self.dir, config, starting=False, usage_fn=usage))


class FeedbackTest(TempDirTest):
    def test_native_events_preserved_without_interpretation(self) -> None:
        events = [
            make_ev(BIG * 1000, ecodes.EV_FF, 0, 1),
            make_ev(S, ecodes.EV_FF, 0x60, 0xFFFF),  # ganho não é efeito
            make_ev(S, ecodes.EV_FF_STATUS, 3, 0),
        ]
        records = [feedback_record_from_event("s1", i, e, S) for i, e in enumerate(events)]
        self.assertEqual([(r.event_code, r.event_value, r.effect_id) for r in records],
                         [(0, 1, 0), (0x60, 0xFFFF, None), (3, 0, 3)])
        self.assertIsNone(feedback_record_from_event("s1", 0, make_ev(S, ecodes.EV_ABS, 0, 1), S))

    def test_empty_file_and_status_distinction(self) -> None:
        path = self.dir / "feedback.parquet"
        with ParquetBatchWriter(path, FEEDBACK_SCHEMA):
            pass
        self.assertEqual(list(iter_rows(path, FEEDBACK_SCHEMA)), [])
        caps = {ecodes.EV_FF: [80, 96]}
        empty = feedback_summary(capabilities=caps, capture_available=True)
        some = feedback_summary(capabilities=caps, capture_available=True, events_observed=2)
        off = feedback_summary(capabilities=None, capture_available=False, failures=("sem EV_FF",))
        self.assertEqual(
            [s["status"] for s in (empty, some, off)],
            ["available_no_events", "captured_events", "unavailable"],
        )
        self.assertEqual(empty["events_observed"], 0)
        self.assertIsNone(off["events_observed"])
        self.assertEqual(empty["device_capabilities"]["ev_ff_codes"], [80, 96])


class ClockSamplerTest(TempDirTest):
    def test_samples_at_start_periodically_and_end(self) -> None:
        path = self.dir / "clock_samples.jsonl"
        twice = threading.Event()
        count = [0]

        def sample():
            count[0] += 1
            if count[0] == 2:
                twice.set()
            return pair(count[0] * S)

        sampler = ClockSampler(JsonlClockSink(path), sample_fn=sample)
        sampler.start()
        self.assertTrue(twice.wait(5))
        self.assertTrue(sampler.stop())
        samples = list(iter_clock_samples(path))
        self.assertEqual(len(samples), sampler.samples_written)
        self.assertGreaterEqual(len(samples), 3)
        self.assertEqual(samples[0], pair(S))
        with self.assertRaises(FileExistsError):
            JsonlClockSink(path)

    def test_failures_are_visible(self) -> None:
        sink = mock.Mock()
        sink.write.side_effect = [None, OSError("disco cheio"), OSError("disco cheio")]
        sampler = ClockSampler(sink)
        sampler.start()
        sampler._thread.join(5)
        self.assertFalse(sampler.stop())
        self.assertIn("disco cheio", sampler.failure)
        with self.assertRaises(ValueError):
            ClockSampler(sink, sample_hz=0.5)


class WindowTest(unittest.TestCase):
    TREE = '  0x2a "FPV Drone Simulator": ("a" "b")  1920x1080+0+0  +0+0\n'
    INFO = (
        "Absolute upper-left X:  1920\nAbsolute upper-left Y:  0\n"
        "Width: 1920\nHeight: 1080\nMap State: IsViewable\n"
    )

    def runner(self, tree, info=INFO):
        return lambda command: tree if "-tree" in command else info

    def test_discovery_and_failures(self) -> None:
        region = resolve_region(window_name="fpv drone", display=":1", runner=self.runner(self.TREE))
        self.assertEqual((region.x, region.width, region.window_id), (1920, 1920, 0x2A))
        for tree, info in (
            ("", self.INFO),
            (self.TREE * 2, self.INFO),
            (self.TREE, self.INFO.replace("IsViewable", "IsUnMapped")),
            (self.TREE, self.INFO.replace("Width: 1920", "Width: 1919")),
        ):
            with self.assertRaises(WindowDiscoveryError):
                resolve_region(window_name="FPV", display=":1", runner=self.runner(tree, info))

    def test_command_matches_validated_profile(self) -> None:
        region = resolve_region(explicit=WindowRegion(10, 20, 1920, 1080))
        command = " ".join(build_ffmpeg_command(VideoConfig(), region, Path("session.mp4")))
        for part in (
            "-thread_queue_size 64 -f x11grab -draw_mouse 0 -framerate 60",
            "-video_size 1920x1080 -i :1+10,20 -an -copyts -vf showinfo,setpts=PTS-STARTPTS",
            "-c:v h264_nvenc -preset p2 -tune ll -bf 0 -g 60 -rc vbr -cq 21 -b:v 0",
            "-pix_fmt yuv420p -fps_mode passthrough -enc_time_base -1 -video_track_timescale 1000000",
        ):
            self.assertIn(part, command)


class CaptureProcessTest(TempDirTest):
    def capture(self, command, **kwargs) -> VideoCapture:
        paths = SessionPaths(self.dir)
        capture = VideoCapture(
            command, showinfo_path=paths.showinfo_raw, log_path=paths.recorder_log,
            output_path=paths.video, **kwargs,
        )
        capture.start()
        self.addCleanup(capture.stop)
        return capture

    def test_stubborn_process_is_escalated_and_reported(self) -> None:
        script = (
            "import signal,sys,time\n"
            "signal.signal(signal.SIGINT, signal.SIG_IGN); signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
            "print('[Parsed_showinfo_0 @ 0x1] config in time_base: 1/1000000, frame_rate: 60/1', file=sys.stderr)\n"
            "print('[Parsed_showinfo_0 @ 0x1] n:   0 pts:  5 pts_time:0 x checksum:AB', file=sys.stderr, flush=True)\n"
            "time.sleep(60)\n"
        )
        capture = self.capture([sys.executable, "-c", script], stop_timeouts_s=(0.2, 0.2, 0.2, 5.0))
        self.assertTrue(capture.wait_for_frames(1, 10))
        result = capture.stop()
        self.assertEqual((result.stop_method, result.frames_logged), ("sigkill", 1))
        self.assertFalse(result.ok)

    def test_early_exit_and_bad_lines_fail(self) -> None:
        script = "import sys; print('[Parsed_showinfo_0 @ 0x1] n: lixo', file=sys.stderr)"
        capture = self.capture([sys.executable, "-c", script])
        capture._process.wait(10)
        result = capture.stop()
        self.assertEqual((result.stop_method, result.parse_errors), ("already_exited", 1))
        self.assertFalse(result.ok)
        with self.assertRaises(VideoCaptureError):
            VideoCapture(
                ["x"], showinfo_path=SessionPaths(self.dir).showinfo_raw,
                log_path=self.dir / "l", output_path=self.dir / "session.mp4",
            ).start()

    @unittest.skipUnless(HAS_FFMPEG, "ffmpeg/ffprobe ausentes")
    def test_synthetic_video_correspondence_end_to_end(self) -> None:
        """FFmpeg real com fonte lavfi e libx264: valida parsing e pareamento, não a captura X11."""
        paths = SessionPaths(self.dir)
        command = [
            "ffmpeg", "-y", "-hide_banner", "-re", "-f", "lavfi",
            "-i", "testsrc2=size=128x96:rate=30", "-an", "-copyts",
            "-vf", f"settb=1/1000000,setpts=PTS+{OFF // S}/TB,showinfo,setpts=PTS-STARTPTS",
            "-c:v", "libx264", "-preset", "ultrafast", "-bf", "0", "-g", "10",
            "-pix_fmt", "yuv420p", "-fps_mode", "passthrough", "-enc_time_base", "-1",
            "-video_track_timescale", "1000000",
            "-movflags", "+frag_keyframe+empty_moov+default_base_moof", str(paths.video),
        ]
        capture = self.capture(command)
        self.assertTrue(capture.wait_for_frames(20, 20))
        result = capture.stop()
        self.assertTrue(result.ok, result)
        source = VideoFrameSource("s1")
        raw = list(source.iter_raw_frames(paths))
        self.assertEqual(len(raw), result.frames_logged)
        self.assertEqual(source.max_pts_error_ns, 0)

        lines = paths.showinfo_raw.read_text().splitlines(keepends=True)
        shifted = json.loads(lines[5])
        shifted["pts"] += 10**9
        for content, message in (
            (lines[:-1], "Contagens"),
            (lines + lines[-1:], "Contagens"),
            (lines[:5] + [json.dumps(shifted) + "\n"] + lines[6:], "diverge"),
        ):
            paths.showinfo_raw.write_text("".join(content))
            with self.assertRaisesRegex(FrameCorrespondenceError, message):
                list(VideoFrameSource("s1").iter_raw_frames(paths))


class ClockLimitPersistenceTest(TempDirTest):
    def test_persisted_samples_keep_clock_limits(self) -> None:
        path = self.dir / "clock_samples.jsonl"
        sink = JsonlClockSink(path)
        for t in (0, 5 * S, 11 * S):
            sink.write(pair(t))
        sink.close()
        mapper = ClockMapper(iter_clock_samples(path))
        frames = list(build_frame_records(
            [RawVideoFrame("s1", i, source_pts_raw=(MONO0 + OFF + t) // 1000)
             for i, t in enumerate((S, 8 * S, 16 * S + 1000))],
            clock_mapper=mapper,
        ))
        self.assertEqual([f.clock_reliable for f in frames], [True, False, False])


if __name__ == "__main__":
    unittest.main()
