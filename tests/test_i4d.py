"""I4-D: validador definitivo, critérios, anotações e memória. Somente fontes simuladas."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import shutil
import sys
import tracemalloc
import unittest
from unittest import mock

from evdev import ecodes
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from neuropilot.recorder import cli
from neuropilot.recorder.annotations import Exclusion, content_digest
from neuropilot.recorder.config import SessionState, ValidationConfig
from neuropilot.recorder.controller import ActionRecord
from neuropilot.recorder.stats import FrameTiming, NsHistogram
from neuropilot.recorder.storage import DATASET_SCHEMA, FRAMES_SCHEMA, iter_rows
from neuropilot.recorder.sync import FrameRecord, SyncMetrics, synchronize_stream
from neuropilot.recorder import validator
from neuropilot.recorder.validator import (
    ValidationError, build_checksums, file_digest, iter_training_frames, validate_session,
)
from test_i4c import (
    CONTROL_LENIENT, Device, SessionTestCase, Source, axis_batch, event, setUpModule, tearDownModule,
)

MS = 1_000_000


class DistortedSource(Source):
    """Altera somente o PTS do arquivo (cadência), preservando os instantes de captura."""

    def __init__(self, ref, session_id, intervals) -> None:
        super().__init__(ref, session_id)
        self.intervals = intervals

    def iter_raw_frames(self, paths):
        pts = 0
        for index, frame in enumerate(super().iter_raw_frames(paths)):
            if index:
                pts += self.intervals(index)
            yield replace(frame, pts_raw=pts // 1000)


class Recorded(SessionTestCase):
    def config(self, **kwargs):
        # Cadência com os limites reais (o PTS é sintético); controle testado por injeção.
        return replace(super().config(**kwargs), validation=ValidationConfig(**CONTROL_LENIENT))

    def record(self, *, duration=2.0, intervals=None, ff=True, hooks=None):
        self.device = Device(ff=ff)
        shutil.rmtree(self.root / "t1", ignore_errors=True)
        hooks = hooks or {
            5: lambda: self.device.push(axis_batch(2000)),
            20: lambda: self.device.push(
                [event(ecodes.EV_KEY, ecodes.BTN_WEST, 1),
                 event(ecodes.EV_SYN, ecodes.SYN_REPORT, 0)]),
        }
        def source(sid, **_kw):
            return DistortedSource(self.captures, sid, intervals or (lambda _i: 16 * MS))

        self.source = source
        session = self.session(
            config=self.config(duration=duration), capture={"hooks": hooks},
            frame_source_factory=source,
        )
        outcome = session.run()
        self.dir = self.root / "t1"
        return outcome

    def validate(self, **kwargs) -> dict:
        kwargs.setdefault("frame_source_factory", self.source)
        return validate_session(self.dir, **kwargs)

    def evidence(self, **changes) -> None:
        path = self.dir / "capture_evidence.json"
        data = json.loads(path.read_text())
        for key, value in changes.items():
            data[key] = value(data[key]) if callable(value) else value
        path.write_text(json.dumps(data))

    def reseal(self) -> None:
        """Atualiza as somas para exercitar as verificações de conteúdo isoladamente."""
        self.evidence(checksums=build_checksums(self.dir))

    def capture_ns(self) -> list[int]:
        return [row["capture_ns"] for row in iter_rows(self.dir / "frames.parquet", FRAMES_SCHEMA)]

    def annotate(self, *records, review=None) -> None:
        lines = [{"type": "exclusion", "session_id": "t1", "reason": "reinício",
                  "origin": "manual", "status": "confirmed", **item} for item in records]
        if review:
            lines.append({"type": "review", "session_id": "t1", "status": review, "origin": "manual",
                          "content_digest": self.digest_of(lines)})
        (self.dir / "annotations.jsonl").write_text("".join(json.dumps(x) + "\n" for x in lines))


    def digest_of(self, lines) -> str:
        """O que o revisor copiaria do relatório para o registro de aprovação."""
        try:
            items = [Exclusion(x["start_ns"], x["end_ns"], x["reason"], x["origin"], x["status"])
                     for x in lines]
            return content_digest("t1", items, {
                name: file_digest(self.dir / name)["sha256"]
                for name in ("session.mp4", "frames.parquet")})
        except (OSError, TypeError):
            return "0" * 64


class StructureTest(Recorded):
    def test_validator_reproducibility_and_structural_failures(self) -> None:
        self.record()
        report = self.validate()
        self.assertEqual(report["technical_status"], "approved", report["rejection_reasons"])
        self.assertEqual(report["rejection_reasons"], ["semantic_review_pending"])
        self.assertEqual(report, self.validate())
        self.assertEqual(report["semantic"]["restart_markers_total"], 1)
        self.assertEqual(report["semantic"]["intervals"], [])
        json.dumps(report, allow_nan=False)

        pristine = self.root / "pristine"
        shutil.copytree(self.dir, pristine)

        def rewrite(name, change):
            path = self.dir / name
            table = pq.read_table(path)
            rows = table.to_pylist()
            change(rows)
            pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), path)
            self.reseal()

        def journal(change):
            path = self.dir / "actions.jsonl"
            lines = path.read_text().splitlines()
            change(lines)
            path.write_text("\n".join(lines) + "\n")
            self.reseal()

        def metadata(**changes):
            path = self.dir / "metadata.json"
            path.write_text(json.dumps({**json.loads(path.read_text()), **changes}))

        def corrupt(name):
            (self.dir / name).write_bytes(b"lixo")
            self.reseal()

        def controller(**changes):
            self.evidence(controller=lambda stats: {**stats, **changes})

        cases = {
            "artifact_missing: session.mp4": lambda: (self.dir / "session.mp4").unlink(),
            "artifact_missing: actions.jsonl": lambda: (self.dir / "actions.jsonl").unlink(),
            "checksum_mismatch: session.mp4": lambda: (self.dir / "session.mp4").write_bytes(b"x"),
            "frames_check_failed": lambda: corrupt("frames.parquet"),
            "dataset_check_failed": lambda: (
                pq.write_table(pa.table({"x": [1]}), self.dir / "dataset.parquet"), self.reseal()),
            "schema_version_unsupported": lambda: metadata(schema_version="9.9"),
            "metadata_evidence_mismatch: session_id": lambda: metadata(session_id="outra"),
            "dataset_resynchronization_mismatch": lambda: rewrite(
                "dataset.parquet", lambda rows: rows[3].update(action_id=999)),
            "positive_delta_ns": lambda: rewrite(
                "dataset.parquet", lambda rows: rows[3].update(delta_ns=5)),
            "dataset_row_count_mismatch": lambda: rewrite("dataset.parquet", lambda rows: rows.pop()),
            "video_frames_mismatch": lambda: rewrite(
                "frames.parquet", lambda rows: rows[2].update(capture_ns=rows[2]["capture_ns"] + 1)),
            "frame_count_mismatch": lambda: self.evidence(
                capture=lambda c: {**c, "frames_logged": c["frames_logged"] + 1}),
            "journal_parquet_mismatch": lambda: journal(lambda lines: lines.pop()),
            "journal_check_failed": lambda: journal(lambda lines: lines.append('{"trunc')),
            "action_id_not_contiguous": lambda: rewrite(
                "actions.parquet", lambda rows: rows[4].update(action_id=rows[3]["action_id"])),
            "action_count_mismatch": lambda: self.evidence(actions_written=1),
            "controller_evidence: stop_confirmed": lambda: controller(stop_confirmed=False),
            "controller_evidence: disconnected": lambda: controller(disconnected=True),
            "capture_integrity_missing": lambda: controller(integrity=None),
            "video_capture_not_cleanly_finished": lambda: self.evidence(capture=None),
            "recorder_sync_not_fully_consumed": lambda: self.evidence(sync_consumed_fully=False),
            "session_not_completed: failed": lambda: (
                self.evidence(session_status="failed"), metadata(session_status="failed")),
            "capture_evidence_missing": lambda: (self.dir / "capture_evidence.json").unlink(),
            "checksums_missing": lambda: self.evidence(checksums=None),
        }
        self.annotate(review="approved")
        shutil.copy(self.dir / "annotations.jsonl", pristine)
        self.assertTrue(self.validate()["eligible_for_training"])
        for expected, damage in cases.items():
            with self.subTest(expected):
                shutil.rmtree(self.dir)
                shutil.copytree(pristine, self.dir)
                damage()
                # Sem evidência nem metadados legados: o relatório provisório não existe aqui.
                if expected == "capture_evidence_missing":
                    (self.dir / "quality_report.json").unlink()
                result = self.validate()
                self.assertTrue(
                    any(r.startswith(expected) for r in result["rejection_reasons"]),
                    result["rejection_reasons"])
                self.assertEqual(result["technical_status"], "rejected")
                self.assertFalse(result["eligible_for_training"])

    def test_empty_directory_is_an_error(self) -> None:
        with self.assertRaises(ValidationError):
            validate_session(self.root)

    def test_force_feedback_does_not_affect_eligibility(self) -> None:
        self.record(ff=False)
        self.annotate(review="approved")
        report = self.validate()
        self.assertEqual(report["force_feedback"]["status"], "unavailable")
        self.assertTrue(report["eligible_for_training"], report["rejection_reasons"])
        (self.dir / "feedback.parquet").unlink()
        self.assertTrue(self.validate()["eligible_for_training"])

    def test_failure_after_last_frame_stays_rejected(self) -> None:
        import errno

        def stop_hook():
            self.device.push(OSError(errno.ENODEV, "gone"))
            self.device.settle()

        session = self.session(capture={"stop_hook": stop_hook})
        self.assertEqual(session.run().state, SessionState.FAILED)
        self.dir = self.root / "t1"
        self.source = lambda sid, **_kw: Source(self.captures, sid)
        self.annotate(review="approved")
        report = self.validate()
        self.assertEqual(report["technical_status"], "rejected")
        self.assertIn("controller_disconnected", report["rejection_reasons"])


class SemanticTest(Recorded):
    def test_exclusions_review_and_invalid_annotations(self) -> None:
        self.record()
        times = self.capture_ns()
        before = build_checksums(self.dir)
        interval = {"start_ns": times[10], "end_ns": times[20]}

        self.annotate(interval)
        report = self.validate()
        self.assertEqual(report["semantic_review"], "pending")
        self.assertFalse(report["eligible_for_training"])
        self.assertEqual(report["frames"]["semantically_excluded"], 10)  # fim exclusivo
        self.assertEqual(report["frames"]["training_candidates"], len(times) - 10)
        self.assertEqual(report["frames"]["temporally_valid"], len(times))
        self.assertEqual(
            (report["semantic"]["intervals"][0]["first_frame_id"],
             report["semantic"]["intervals"][0]["last_frame_id"]), (10, 19))
        ids = list(iter_training_frames(self.dir))
        self.assertEqual(ids, [i for i in range(len(times)) if not 10 <= i < 20])

        self.annotate(interval, review="approved")
        self.assertTrue(self.validate()["eligible_for_training"])
        self.annotate({**interval, "status": "candidate"}, review="approved")
        report = self.validate()
        self.assertIn("candidate_intervals_unresolved", report["rejection_reasons"])
        self.assertEqual(report["frames"]["in_candidate_intervals"], 10)
        self.annotate({**interval, "status": "rejected"}, review="approved")
        self.assertEqual(self.validate()["frames"]["semantically_excluded"], 0)
        self.annotate({"start_ns": times[0], "end_ns": times[-1] + 1}, review="approved")
        self.assertIn("no_training_frames", self.validate()["rejection_reasons"])

        invalid = [
            [{"start_ns": times[5], "end_ns": times[5]}],
            [{"start_ns": times[9], "end_ns": times[5]}],
            [{"start_ns": times[0] - 1, "end_ns": times[5]}],
            [{"start_ns": times[5], "end_ns": times[-1] + 10**9}],
            [interval, {"start_ns": times[19], "end_ns": times[30]}],
            [{**interval, "session_id": "outra"}],
            [{**interval, "status": "?"}],
            [{**interval, "extra": 1}],
            [{**interval, "start_ns": float(times[10])}],
        ]
        for records in invalid:
            with self.subTest(records=records):
                self.annotate(*records, review="approved")
                report = self.validate()
                self.assertEqual(report["semantic_review"], "invalid_annotations")
                self.assertFalse(report["eligible_for_training"])
                self.assertIsNone(report["frames"]["training_candidates"])
                self.assertEqual(report["technical_status"], "approved")
                with self.assertRaises(ValidationError):
                    list(iter_training_frames(self.dir))
        (self.dir / "annotations.jsonl").write_text("{quebrado\n")
        self.assertEqual(self.validate()["semantic_review"], "invalid_annotations")
        (self.dir / "annotations.jsonl").unlink()
        self.assertEqual(build_checksums(self.dir), before)

    def test_cli_promotes_only_after_review_and_handles_legacy(self) -> None:
        self.record()
        fake = validator.validate_session

        def patched(path, **kwargs):
            return fake(path, frame_source_factory=self.source, **kwargs)

        def run(*argv):
            with mock.patch.object(cli, "validate_session", patched), \
                    mock.patch("sys.stdout"), mock.patch("sys.stderr"):
                return cli.main(list(argv))

        def metadata():
            return json.loads((self.dir / "metadata.json").read_text())

        self.assertEqual(run("validate", str(self.dir)), 6)
        external = self.root / "notes.jsonl"
        self.annotate(review="approved")
        shutil.move(self.dir / "annotations.jsonl", external)
        self.assertEqual(run("validate", str(self.dir), "--annotations", str(external)), 0)
        self.assertFalse(metadata()["eligible_for_training"])  # anotação externa não grava
        shutil.copy(external, self.dir / "annotations.jsonl")
        self.assertEqual(run("validate", str(self.dir)), 0)
        self.assertTrue(metadata()["eligible_for_training"])
        self.assertEqual(run("report", str(self.dir)), 0)

        # Sessão legada (1.3): relatório provisório, sem capture_evidence.json.
        evidence = json.loads((self.dir / "capture_evidence.json").read_text())
        (self.dir / "capture_evidence.json").unlink()
        (self.dir / "quality_report.json").write_text(json.dumps({
            **evidence, "provisional": True, "video": {"capture": evidence["capture"]},
            "synchronization": {"consumed_fully": True}}))
        (self.dir / "metadata.json").write_text(json.dumps({**metadata(), "schema_version": "1.3"}))
        snapshot = {p.name: p.read_bytes() for p in self.dir.iterdir()}
        self.assertEqual(run("report", str(self.dir)), 1)
        self.assertEqual(run("validate", str(self.dir)), 6)
        self.assertEqual(run("validate", str(self.dir), "--output-dir", str(self.dir)), 1)
        out = self.root / "saida"
        self.assertEqual(run("validate", str(self.dir), "--output-dir", str(out)), 6)
        self.assertEqual({p.name: p.read_bytes() for p in self.dir.iterdir()}, snapshot)
        report = json.loads((out / "quality_report.json").read_text())
        self.assertEqual(report["technical_status"], "approved", report["rejection_reasons"])
        self.assertEqual(report["rejection_reasons"], ["legacy_session_without_checksums"])


class CadenceTest(Recorded):
    def reasons(self, intervals, **kwargs) -> list[str]:
        self.record(intervals=intervals, **kwargs)
        report = self.validate()
        self.assertEqual(report["structural_reasons"], [])
        self.assertEqual(report["session_status"], "completed")  # qualidade não muda o estado
        return report["quality_reasons"]

    def test_global_fps(self) -> None:
        reasons = self.reasons(lambda _i: 19 * MS)
        self.assertIn("effective_fps_below_minimum", reasons)
        self.assertNotIn("frame_interval_p95_exceeded", reasons)

    def test_localized_degradation_hidden_by_global_mean(self) -> None:
        reasons = self.reasons(lambda i: 19 * MS if 50 <= i < 120 else 16 * MS, duration=3.0)
        self.assertEqual(reasons, ["local_fps_below_minimum"])

    def test_gap_zero_interval_and_regression(self) -> None:
        reasons = self.reasons(
            lambda i: {30: 150 * MS, 40: 0, 50: -5 * MS}.get(i, 16 * MS))
        for expected in ("frame_gap_exceeded", "zero_frame_interval", "frame_timestamp_regression"):
            self.assertIn(expected, reasons)

    def test_control_and_ratio_limits(self) -> None:
        self.record()
        self.evidence(
            controller=lambda s: {
                **s, "missed_deadlines_count": s["periodic_snapshots_count"],
                "snapshot_abs_jitter_ms": {"p95_ms": 3.0, "p99_ms": 6.0},
                "snapshot_abs_jitter_ns": {"count": 1, "p95": 3_000_000, "p99": 6_000_000}},
            validation_config=lambda c: {
                **c, "min_snapshot_hz": 500.0, "max_latency_p95_ms": 0.0, "max_latency_p99_ms": 0.0,
                "max_missed_deadlines_pct": 1.0, "max_jitter_p95_ms": 2.0, "max_jitter_p99_ms": 5.0})
        run = validator._Validation(self.dir, None, self.source)
        run.run(None)
        for expected in ("missed_deadlines_exceeded", "snapshot_jitter_p95_exceeded",
                         "snapshot_jitter_p99_exceeded", "snapshot_frequency_below_minimum",
                         "event_latency_p95_exceeded", "event_latency_p99_exceeded"):
            self.assertIn(expected, run.quality)
        run.quality, run.valid = [], int(run.frames_total * 0.9)
        run.check_limits()
        self.assertIn("invalid_frame_ratio_exceeded", run.quality)


def _synthetic(count: int):
    """`count` frames a 60 FPS e o dobro de snapshots, em fluxo."""
    step = 1_000_000_000 // 60

    def frames():
        for i in range(count):
            yield FrameRecord(
                "s", i, i * step + 1000, i * step, True, i, 1, 1_000_000, "CLOCK_MONOTONIC",
                i, i, 1, 1_000_000, 0, True, None, False, False, False, None, None)

    def actions():
        for i in range(2 * count):
            t = i * step // 2
            yield ActionRecord(
                session_id="s", action_id=i, timestamp_ns=t, record_type="snapshot",
                record_subtype="initial_snapshot" if i == 0 else "periodic_snapshot",
                event_type=None, event_code=None, event_value=None,
                throttle_raw=0, yaw_raw=0, pitch_raw=0, roll_raw=0,
                throttle=0.0, yaw=0.0, pitch=0.0, roll=0.0,
                kernel_timestamp_ns=None, received_ns=t, snapshot_timestamp_ns=t,
                throttle_updated_ns=0, yaw_updated_ns=0, pitch_updated_ns=0, roll_updated_ns=0,
                state_valid=True, syn_group_id=0, invalid_reason=None, syn_group_end=True,
                syn_report_timestamp_ns=None, acquisition_span_ns=0)

    return frames(), actions()


class MemoryTest(unittest.TestCase):
    def test_percentiles_never_understate_and_limits_are_exact(self) -> None:
        values = [(i * 7919) % 40_000_007 for i in range(5000)] + [-3_000_123, 500_000_000]
        histogram = NsHistogram()
        for value in values:
            histogram.add(value)
        ordered = sorted(values)
        for q, got in zip((0.5, 0.95, 0.99), histogram.quantiles(0.5, 0.95, 0.99)):
            position = (len(ordered) - 1) * q
            low = int(position)
            exact = ordered[low] + (ordered[low + 1] - ordered[low]) * (position - low)
            self.assertGreaterEqual(got, exact - 1e-6)
            self.assertLessEqual(got - exact, 1000)
        for value, over in ((20 * MS, False), (20 * MS + 1, True)):
            histogram = NsHistogram()
            histogram.add(value)
            histogram.add(value)
            histogram.add(30 * MS)
            self.assertEqual(histogram.quantiles(0.5)[0] > 20 * MS, over)

    def test_statistics_memory_is_bounded(self) -> None:
        histogram, timing = NsHistogram(), FrameTiming(60)
        frame = next(_synthetic(1)[0])
        tracemalloc.start()
        try:
            for i in range(1_000_000):
                histogram.add(8_000_000 + i % 700_000)
            for i in range(200_000):
                timing.add(replace(frame, pts_ns=i * 16_666_667))
            current, _peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertLessEqual(histogram.bins, 701)
        self.assertLessEqual(len(timing._window), 61)
        self.assertLess(current, 1_000_000)

    def test_synchronization_memory_does_not_grow_with_length(self) -> None:
        def peak(count: int) -> int:
            frames, actions = _synthetic(count)
            metrics = SyncMetrics()
            tracemalloc.start()
            try:
                for _ in synchronize_stream(frames, actions, metrics=metrics):
                    pass
                result = tracemalloc.get_traced_memory()[1]
            finally:
                tracemalloc.stop()
            self.assertEqual(metrics.valid_samples, count)
            return result

        small, large = peak(5_000), peak(40_000)  # ~11x os frames do teste02
        self.assertLess(large, small * 1.5 + 500_000)


if __name__ == "__main__":
    unittest.main()
