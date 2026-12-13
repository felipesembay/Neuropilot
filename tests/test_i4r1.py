"""I4-R1: regressões dos achados da auditoria integrada. Somente fontes simuladas."""

from __future__ import annotations

from dataclasses import asdict, replace
import errno
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import time
import unittest
from unittest import mock

from evdev import ecodes
import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from neuropilot.recorder import cli, config as config_module, validator
from neuropilot.recorder.config import SessionState, ValidationConfig
from neuropilot.recorder.stats import FrameTiming, NsHistogram
from neuropilot.recorder.storage import ACTIONS_SCHEMA, StorageError, iter_rows
from neuropilot.recorder.sync import sample_clock_pair
from neuropilot.recorder.validator import file_digest, quality_limits
from test_i4c import Capture, SessionTestCase, Source, axis_batch, event, setUpModule, tearDownModule
from test_i4d import MS, Recorded, _synthetic

PRODUCTION = dict(config_module.PRODUCTION_BOUNDS)  # copiado antes de qualquer patch de teste
REAL_VALIDATE = validator.validate_session


class CappedCapture(Capture):
    """Exatamente `limit` frames; depois continua ativo sem produzir."""

    limit = 121

    def _run(self) -> None:
        while not self._stop.wait(0.016):
            if len(self.times) < self.limit:
                self.times.append(time.time_ns())
                hook = self.hooks.get(len(self.times))
                if hook:
                    hook()


class PacedCapture(Capture):
    """60 FPS por prazos absolutos; o PTS vem dos próprios instantes, sem ajuste."""

    def _run(self) -> None:
        base, slot = time.monotonic(), 1
        while not self._stop.wait(max(0.0, base + slot / 60 - time.monotonic())):
            self.times.append(time.time_ns())
            hook = self.hooks.get(len(self.times))
            if hook:
                hook()
            slot += 1


class Base(Recorded):
    def cli(self, *argv: str) -> int:
        def patched(path, **kwargs):
            return REAL_VALIDATE(path, frame_source_factory=self.source, **kwargs)

        with mock.patch.object(cli, "validate_session", patched), \
                mock.patch("sys.stdout"), mock.patch("sys.stderr"):
            return cli.main(list(argv))

    def json_at(self, name: str) -> dict:
        return json.loads((self.dir / name).read_text())

    def keep(self) -> Path:
        target = self.root / "pristine"
        shutil.rmtree(target, ignore_errors=True)
        shutil.copytree(self.dir, target)
        return target

    def restore(self, pristine: Path) -> None:
        shutil.rmtree(self.dir)
        shutil.copytree(pristine, self.dir)


class SemanticBindingTest(Base):
    def test_p0_approval_is_bound_to_reviewed_content(self) -> None:
        session = self.session(
            config=self.config(duration=2.5), capture_factory=self.capped,
            frame_source_factory=lambda sid, **_kw: Source(self.captures, sid),
        )
        self.assertEqual(session.run().state, SessionState.COMPLETED)
        self.dir = self.root / "t1"
        self.source = lambda sid, **_kw: Source(self.captures, sid)
        times = self.capture_ns()
        self.assertEqual(len(times), 121)
        excluded = {"start_ns": times[10], "end_ns": times[20]}

        def status():
            report = self.validate()
            return report["semantic_review"], report["eligible_for_training"], report

        self.annotate(excluded, review="approved")
        approved = (self.dir / "annotations.jsonl").read_text().splitlines()
        review, eligible, report = status()
        self.assertEqual((review, eligible), ("approved", True), report["rejection_reasons"])
        self.assertEqual(report["frames"]["training_candidates"], 111)

        def with_old_review(*intervals):
            self.annotate(*intervals)
            with (self.dir / "annotations.jsonl").open("a") as handle:
                handle.write(approved[-1] + "\n")

        cases = {
            "remoção": (),
            "alteração": ({"start_ns": times[10], "end_ns": times[19]},),
            "motivo": ({**excluded, "reason": "outro"},),
            "status": ({**excluded, "status": "rejected"},),
            "inclusão": (excluded, {"start_ns": times[40], "end_ns": times[50]}),
        }
        for name, intervals in cases.items():
            with self.subTest(name):
                with_old_review(*intervals)
                review, eligible, report = status()
                self.assertEqual((review, eligible), ("pending", False))
                self.assertIn("semantic_review_stale", report["rejection_reasons"])
                self.assertEqual(self.cli("validate", str(self.dir)), 6)
                self.assertFalse(self.json_at("metadata.json")["eligible_for_training"])

        legacy_review = {k: v for k, v in json.loads(approved[-1]).items() if k != "content_digest"}
        self.annotate(excluded)
        with (self.dir / "annotations.jsonl").open("a") as handle:
            handle.write(json.dumps(legacy_review) + "\n")
        before = (self.dir / "annotations.jsonl").read_bytes()
        self.assertEqual(status()[:2], ("pending", False))
        self.assertEqual((self.dir / "annotations.jsonl").read_bytes(), before)  # nada é reaprovado
        self.annotate(excluded, review="approved")
        self.assertEqual(status()[:2], ("approved", True))

    def capped(self, paths):
        self.captures.append(CappedCapture(paths, hooks={5: lambda: self.device.push(axis_batch(2000))}))
        return self.captures[-1]


class TerminalRejectionTest(Base):
    def eligible(self) -> Path:
        self.record()
        self.annotate(review="approved")
        self.assertEqual(self.cli("validate", str(self.dir)), 0)
        self.assertTrue(self.json_at("metadata.json")["eligible_for_training"])
        return self.keep()

    def corrupt_journal(self) -> bytes:
        path = self.dir / "actions.jsonl"
        original = path.read_bytes()
        path.write_bytes(original + b'{"invalid": 1}\n')
        return original

    def assert_terminal(self) -> None:
        metadata = self.json_at("metadata.json")
        report = self.json_at("quality_report.json")
        self.assertFalse(metadata["eligible_for_training"])
        self.assertFalse(report["eligible_for_training"])
        self.assertEqual((metadata["session_status"], report["session_status"]), ("rejected",) * 2)
        self.assertEqual(metadata["terminal_rejection"], report["terminal_rejection"])
        self.assertTrue((self.dir / "rejection.json").is_file())

    def test_p1_01_restoring_artifacts_does_not_promote(self) -> None:
        self.eligible()
        original = self.corrupt_journal()
        self.assertEqual(self.cli("validate", str(self.dir)), 3)
        self.assert_terminal()
        (self.dir / "actions.jsonl").write_bytes(original)
        self.assertEqual(self.cli("validate", str(self.dir)), 3)
        self.assert_terminal()
        self.assertIn("terminal_structural_rejection",
                      self.json_at("quality_report.json")["rejection_reasons"])
        (self.dir / "rejection.json").unlink()  # metadados e relatório ainda guardam a decisão
        self.assertEqual(self.cli("validate", str(self.dir)), 3)
        self.assert_terminal()

    def test_p1_01_external_output_still_persists_rejection(self) -> None:
        pristine = self.eligible()
        original = self.corrupt_journal()
        self.assertEqual(self.cli("validate", str(self.dir), "--output-dir", str(self.root / "o")), 3)
        (self.dir / "actions.jsonl").write_bytes(original)
        self.assertEqual(self.cli("validate", str(self.dir)), 3)
        self.restore(pristine)
        self.assertEqual(self.cli("validate", str(self.dir)), 0)

    def corrupted_export(self, output: Path) -> bytes:
        """Fixture elegível, diário corrompido e `validate --output-dir`."""
        self.eligible()
        original = self.corrupt_journal()
        self.export_code = self.cli("validate", str(self.dir), "--output-dir", str(output))
        return original

    def assert_local_records(self) -> None:
        self.assert_terminal()
        report = self.json_at("quality_report.json")
        self.assertEqual(self.json_at("rejection.json")["reasons"],
                         report["terminal_rejection"]["reasons"])
        self.assertEqual(self.json_at("metadata.json")["rejection_reasons"],
                         report["rejection_reasons"])

    def assert_stays_terminal(self, original: bytes) -> None:
        (self.dir / "actions.jsonl").write_bytes(original)
        for _ in range(2):
            self.assertEqual(self.cli("validate", str(self.dir)), 3)
            self.assert_local_records()

    def test_p1_01_successful_export_updates_local_records(self) -> None:
        output = self.root / "o"
        original = self.corrupted_export(output)
        self.assertEqual(self.export_code, 3)
        self.assert_local_records()
        self.assertEqual(json.loads((output / "quality_report.json").read_text()),
                         self.json_at("quality_report.json"))
        self.assert_stays_terminal(original)

    def test_p1_01_output_dir_is_an_existing_file(self) -> None:
        output = self.root / "arquivo"
        output.write_text("x")
        original = self.corrupted_export(output)
        self.assertEqual(self.export_code, 1)
        self.assertEqual(output.read_text(), "x")
        self.assert_local_records()
        self.assert_stays_terminal(original)

    def test_p1_01_export_write_failure(self) -> None:
        with mock.patch.object(cli, "write_json_atomic", side_effect=StorageError("disco cheio")):
            original = self.corrupted_export(self.root / "o")
        self.assertEqual(self.export_code, 1)
        self.assertFalse((self.root / "o" / "quality_report.json").exists())
        self.assert_local_records()
        self.assert_stays_terminal(original)

    def test_p1_01_partial_local_publication_keeps_marker(self) -> None:
        pristine = self.eligible()
        write = validator.write_json_atomic
        for failing in ("rejection.json", "metadata.json", "quality_report.json"):
            with self.subTest(failing):
                self.restore(pristine)
                original = self.corrupt_journal()

                def partial(path, data, failing=failing):
                    if Path(path).name == failing:
                        raise StorageError("falha simulada")
                    write(path, data)

                with mock.patch.object(validator, "write_json_atomic", partial):
                    self.assertEqual(self.cli("validate", str(self.dir)), 1)
                records = [name for name in ("rejection.json", "metadata.json", "quality_report.json")
                           if (self.dir / name).exists()
                           and (name == "rejection.json" or self.json_at(name).get("terminal_rejection"))]
                self.assertEqual(len(records), 2, records)
                if failing != "rejection.json":  # leitor recusa o conjunto inconsistente
                    self.assertEqual(self.cli("report", str(self.dir)), 1)
                with self.assertRaises(validator.ValidationError):
                    list(validator.iter_training_frames(self.dir))
                self.assert_stays_terminal(original)

    def test_p1_01_recorder_partial_publication_keeps_marker(self) -> None:
        write = validator.write_json_atomic
        real = validator.validate_session

        def rejected(path, **kwargs):
            (Path(path) / "actions.jsonl").write_bytes(b"{}\n")
            return real(path, **kwargs)

        def partial(path, data):
            if Path(path).name == "quality_report.json":
                raise StorageError("falha simulada")
            write(path, data)

        with mock.patch("neuropilot.recorder.session.validate_session", rejected), \
                mock.patch.object(validator, "write_json_atomic", partial):
            outcome = self.record()
        self.assertEqual(outcome.state, SessionState.REJECTED)
        metadata = self.json_at("metadata.json")
        self.assertEqual(metadata["session_status"], "rejected")
        self.assertEqual(metadata["terminal_rejection"]["reasons"],
                         self.json_at("rejection.json")["reasons"])

    def test_p1_01_quality_semantic_and_transient_are_not_terminal(self) -> None:
        pristine = self.eligible()
        self.evidence(controller=lambda s: {**s, "missed_deadlines_count": 10**6},
                      validation_config=lambda c: {**c, "max_missed_deadlines_pct": 1.0})
        self.assertEqual(self.cli("validate", str(self.dir)), 3)
        self.assertEqual(self.json_at("metadata.json")["session_status"], "completed")
        self.assertFalse((self.dir / "rejection.json").exists())

        self.restore(pristine)
        with mock.patch.object(validator._Validation, "check_journal", side_effect=OSError("E/S")):
            self.assertEqual(self.cli("validate", str(self.dir)), 1)
        report = self.json_at("quality_report.json")
        self.assertTrue(report["execution_errors"])
        self.assertIsNone(report["terminal_rejection"])
        self.assertFalse(self.json_at("metadata.json")["eligible_for_training"])
        self.assertEqual(self.cli("validate", str(self.dir)), 0)

        (self.dir / "annotations.jsonl").unlink()
        self.assertEqual(self.cli("validate", str(self.dir)), 6)
        self.assertFalse((self.dir / "rejection.json").exists())

    def test_p1_01_recorder_validator_failure_is_retryable(self) -> None:
        with mock.patch("neuropilot.recorder.session.validate_session", side_effect=OSError("x")):
            outcome = self.record()
        self.assertEqual(outcome.state, SessionState.COMPLETED)
        self.assertTrue(any(r.startswith("validator_error_at_record") for r in outcome.rejection_reasons))
        self.annotate(review="approved")
        self.assertEqual(self.cli("validate", str(self.dir)), 0)


class EvidenceTest(Base):
    def test_p1_02_each_missing_or_contradictory_evidence_blocks(self) -> None:
        self.record()
        self.annotate(review="approved")
        self.assertTrue(self.validate()["eligible_for_training"])
        pristine = self.keep()

        def drop(key):
            return lambda: self.evidence_drop(key)

        def nested(section, key, value=...):
            def change(data):
                data = dict(data)
                if value is ...:
                    del data[key]
                else:
                    data[key] = value
                return data
            return lambda: self.evidence(**{section: change})

        def metadata(**changes):
            path = self.dir / "metadata.json"
            path.write_text(json.dumps({**self.json_at("metadata.json"), **changes}))

        def append_log():
            with (self.dir / "recorder.log").open("a") as handle:
                handle.write("tarde demais\n")

        def both(version):
            return lambda: (metadata(schema_version=version), self.evidence(schema_version=version))

        cases = {
            **{f"sem {key}": drop(key) for key in validator._EVIDENCE_FIELDS},
            **{f"sem hash {name}": nested("checksums", name)
               for name in ("_showinfo_frames.jsonl", "recorder.log", "session.mp4")},
            **{f"sem {key}": nested("controller", key) for key, _ in validator._SHUTDOWN},
            "sem integridade": nested("controller", "integrity"),
            "sem limite": nested("validation_config", "max_latency_p99_ms"),
            "produtores ativos": nested("controller", "integrity", {
                "producers_stopped": False, "unrecoverable_integrity_loss": False, "total": 0,
                "counts_by_type": {}, "initial_events": [], "truncated": False}),
            "disconnect_ns contraditório": nested("controller", "disconnect_ns", 5),
            "log alterado": append_log,
            "showinfo ausente": lambda: (self.dir / "_showinfo_frames.jsonl").unlink(),
            "schema metadados": lambda: metadata(schema_version="1.3"),
            "schema evidência": lambda: self.evidence(schema_version="1.3"),
            "v1.3 com evidência": both("1.3"),
            "versão desconhecida": both("2.0"),
        }
        for name, damage in cases.items():
            with self.subTest(name):
                self.restore(pristine)
                damage()
                report = self.validate()
                self.assertFalse(report["eligible_for_training"], name)
                json.dumps(report, allow_nan=False)
        for name in ("v1.3 com evidência", "versão desconhecida"):  # nunca são escritas
            self.restore(pristine)
            cases[name]()
            snapshot = {p.name: p.read_bytes() for p in self.dir.iterdir()}
            self.assertNotEqual(self.cli("validate", str(self.dir)), 0)
            self.assertEqual({p.name: p.read_bytes() for p in self.dir.iterdir()}, snapshot)

    def evidence_drop(self, key: str) -> None:
        path = self.dir / "capture_evidence.json"
        data = json.loads(path.read_text())
        del data[key]
        path.write_text(json.dumps(data))

    def test_p1_02_recorder_log_is_sealed(self) -> None:
        self.record()
        sealed = self.json_at("capture_evidence.json")["checksums"]["recorder.log"]
        self.assertEqual(file_digest(self.dir / "recorder.log"), sealed)


class OneSampleSampler:
    """Série insuficiente: uma única amostra no meio da captura."""

    def __init__(self, sink, *, sample_hz) -> None:
        import threading

        self.sink, self.failure = sink, None
        self.timer = threading.Timer(1.0, lambda: sink.write(sample_clock_pair()))

    def start(self) -> None:
        self.timer.start()

    def stop(self) -> bool:
        self.timer.join()
        self.sink.close()
        return True


class ClockCoverageTest(Base):
    def test_p1_03_single_intermediate_sample_is_ineligible(self) -> None:
        def capped(paths):
            self.captures.append(CappedCapture(paths, hooks={5: lambda: self.device.push(axis_batch(9))}))
            return self.captures[-1]

        session = self.session(
            config=self.config(duration=2.0), capture_factory=capped, sampler_factory=OneSampleSampler,
            frame_source_factory=lambda sid, **_kw: Source(self.captures, sid))
        outcome = session.run()
        self.assertEqual(outcome.state, SessionState.REJECTED)
        for reason in ("clock_series_insufficient", "clock_coverage_start_missing",
                       "clock_coverage_end_missing"):
            self.assertIn(reason, outcome.rejection_reasons)

    def test_p1_03_coverage_and_gap_limits(self) -> None:
        start, step = 10_000_000_000, 1_000_000_000

        def reasons(marks, first=start, last=start + 2 * step):
            with tempfile.TemporaryDirectory() as directory:
                run = validator._Validation.__new__(validator._Validation)
                run.paths = config_module.SessionPaths(Path(directory))
                run.paths.clock_samples.write_text("".join(
                    json.dumps({"mono_before_ns": m, "real_ns": m + 10**18, "mono_after_ns": m}) + "\n"
                    for m in marks))
                run.structural, run.first_ns, run.last_ns = [], first, last
                run.check_clock()
                return run.structural

        exact = [start, start + step, start + 2 * step]
        self.assertEqual(reasons(exact), [])
        self.assertEqual(reasons(exact, first=start - 1), ["clock_coverage_start_missing"])
        self.assertEqual(reasons(exact, last=start + 2 * step + 1), ["clock_coverage_end_missing"])
        gap = validator.CLOCK_MAX_NOMINAL_GAP_NS
        self.assertEqual(reasons([start, start + gap], last=start + gap), [])
        self.assertEqual(reasons([start, start + gap + 1], last=start + gap), ["clock_cadence_gap_exceeded"])
        self.assertIn("clock_series_not_monotonic", reasons([start, start + step, start + step, start + 2 * step]))
        self.assertIn("clock_series_insufficient", reasons([start], last=start))
        self.assertIn("clock_series_insufficient", reasons([]))


class IncompleteGroupTest(Base):
    def test_p1_04_controller_preserves_evidence_without_committing(self) -> None:
        recorder = self.controller(self.config().controller)
        recorder.open()
        recorder.start()
        recorder.process_input_event(event(ecodes.EV_ABS, ecodes.ABS_X, 31000))
        recorder.stop()
        recorder.stop()
        records = recorder.drain_records()
        stats = recorder.stats()
        recorder.close()
        self.assertNotIn(31000, [r.yaw_raw for r in records] + [r.event_value for r in records])
        self.assertEqual(stats["integrity"]["counts_by_type"], {"incomplete_syn_group": 1})
        detail = stats["integrity"]["initial_events"][0]
        self.assertEqual((detail["events_total"], detail["events"][0]["value"]), (1, 31000))
        self.assertFalse(stats["state_valid"])
        self.assertEqual(stats["syn_report_count"], 0)

    def test_p1_04_session_stays_ineligible(self) -> None:
        def stop_hook():
            self.device.push([event(ecodes.EV_ABS, ecodes.ABS_X, 31000)])
            self.device.settle()

        session = self.session(
            config=self.config(duration=1.5),
            capture={"stop_hook": stop_hook, "hooks": {5: lambda: self.device.push(axis_batch(9))}},
            frame_source_factory=lambda sid, **_kw: Source(self.captures, sid))
        outcome = session.run()
        self.assertEqual(outcome.state, SessionState.REJECTED)
        self.assertIn("capture_incomplete_syn_group", outcome.rejection_reasons)
        self.dir, self.source = self.root / "t1", lambda sid, **_kw: Source(self.captures, sid)
        self.annotate(review="approved")
        self.assertFalse(self.validate()["eligible_for_training"])
        self.assertNotIn(31000, [r["yaw_raw"] for r in iter_rows(self.dir / "actions.parquet", ACTIONS_SCHEMA)])


class NumericTest(unittest.TestCase):
    """Sem patch: limites de produção reais."""

    def test_p1_05_config_domains(self) -> None:
        for field, value in (
            ("max_frame_gap_ms", math.inf), ("max_interval_p95_ms", math.nan),
            ("max_invalid_ratio", 1.5), ("max_invalid_ratio", -0.1), ("max_jitter_p95_ms", True),
            ("min_effective_fps", "57"), ("min_effective_fps", 56.999), ("max_interval_p95_ms", 20.001),
            ("min_window_fps", 0.0), ("local_window_s", 0.001), ("min_snapshot_hz", 0.0),
            ("max_missed_deadlines_pct", 101.0), ("target_fps", 30),
        ):
            with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                ValidationConfig(**{field: value})
        ValidationConfig(min_effective_fps=58.0, max_interval_p95_ms=18.0)  # endurecer é permitido

    def limits(self, *, interval=16 * MS, window=60, periodic_span=None, p95=0, p99=0, missed=0,
               latency=1, invalid=0) -> list[str]:
        timing = FrameTiming(60)
        timing.count, timing.first_ns, timing.last_ns = 101, 0, 100 * interval
        for _ in range(100):
            timing.intervals.add(interval)
        timing.min_window_frames = window
        histogram = NsHistogram()
        histogram.add(latency)
        return quality_limits(
            ValidationConfig(), timing=timing, periodic=119, span_ns=periodic_span or 1_000_000_000,
            jitter_p95_ns=p95, jitter_p99_ns=p99, missed=missed, recorded_periodic=99,
            latency=histogram, invalid=invalid, total=100)

    def test_p1_05_exact_limits_in_original_units(self) -> None:
        self.assertEqual(self.limits(), [])
        for name, at, beyond, reason in (
            ("p95", 2_000_000, 2_000_001, "snapshot_jitter_p95_exceeded"),
            ("p99", 5_000_000, 5_000_001, "snapshot_jitter_p99_exceeded"),
            ("latency", 5_000_000, 5_000_001, "event_latency_p95_exceeded"),
            ("interval", 17_543_859, 17_543_860, "effective_fps_below_minimum"),
            ("window", 54, 53, "local_fps_below_minimum"),
            ("periodic_span", 1_000_000_000, 1_000_000_001, "snapshot_frequency_below_minimum"),
            ("missed", 1, 2, "missed_deadlines_exceeded"),
            ("invalid", 1, 2, "invalid_frame_ratio_exceeded"),
        ):
            with self.subTest(name):
                self.assertNotIn(reason, self.limits(**{name: at}))
                self.assertIn(reason, self.limits(**{name: beyond}))
                inner = at + 1 if name == "window" else at - 1
                self.assertNotIn(reason, self.limits(**{name: inner}))
        self.assertNotIn("frame_interval_p95_exceeded", self.limits(interval=20 * MS))
        self.assertIn("frame_interval_p95_exceeded", self.limits(interval=20 * MS + 1))
        self.assertNotIn("frame_gap_exceeded", self.limits(interval=100 * MS))
        self.assertIn("frame_gap_exceeded", self.limits(interval=100 * MS + 1))
        self.assertIn("snapshot_jitter_p95_unavailable", self.limits(p95=None))
        self.assertIn("snapshot_jitter_p95_exceeded", self.limits(p95=math.nan))


class NumericEvidenceTest(Base):
    def test_p1_05_counterexamples_from_evidence(self) -> None:
        self.record()
        self.annotate(review="approved")
        pristine = self.keep()

        def jitter(ms, ns):
            return lambda: self.evidence(validation_config=lambda c: {
                **c, "max_jitter_p95_ms": 2.0}, controller=lambda s: {
                **s, "snapshot_abs_jitter_ms": {**s["snapshot_abs_jitter_ms"], "p95_ms": ms},
                "snapshot_abs_jitter_ns": {**s["snapshot_abs_jitter_ns"], "p95": ns}})

        def limit(name, value):
            return lambda: self.evidence(validation_config=lambda c: {**c, name: value})

        for name, damage, reason in (
            ("2.000001 ms", jitter(2.0, 2_000_001), "snapshot_jitter_p95_exceeded"),
            ("ms sem ns", lambda: self.evidence(controller=lambda s: {
                **s, "snapshot_abs_jitter_ms": {"p95_ms": 2.000001, "p99_ms": 2.1}}),
             "snapshot_jitter_evidence_contradictory"),
            ("NaN", jitter(math.nan, math.nan), "snapshot_jitter_evidence_invalid"),
            ("gap infinito", limit("max_frame_gap_ms", math.inf), "validation_config_invalid"),
            ("razão 1.5", limit("max_invalid_ratio", 1.5), "validation_config_invalid"),
        ):
            with self.subTest(name):
                shutil.rmtree(self.dir)
                shutil.copytree(pristine, self.dir)
                damage()
                report = self.validate()
                self.assertTrue(any(r.startswith(reason) for r in report["rejection_reasons"]),
                                report["rejection_reasons"])
                self.assertFalse(report["eligible_for_training"])
                json.dumps(report, allow_nan=False)


class FeedbackCoherenceTest(Base):
    def test_p2_01_contradictions_mark_compromised_without_blocking(self) -> None:
        self.record(hooks={
            5: lambda: self.device.push(axis_batch(2000)),
            8: lambda: self.device.push(
                [event(ecodes.EV_FF, 3, 1), event(ecodes.EV_SYN, ecodes.SYN_REPORT, 0)])})
        self.annotate(review="approved")
        report = self.validate()
        self.assertEqual((report["force_feedback"]["status"], report["force_feedback"]["events_verified"]),
                         ("captured_events", 1))
        pristine = self.keep()
        path = self.dir / "feedback.parquet"

        def rewrite(change):
            table = pq.read_table(path)
            rows = table.to_pylist()
            change(rows)
            pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), path)
            self.reseal()

        for name, damage in (
            ("ausente", path.unlink),
            ("hash", lambda: path.write_bytes(path.read_bytes() + b"x")),
            ("schema", lambda: (pq.write_table(pa.table({"x": [1]}), path), self.reseal())),
            ("contagem", lambda: rewrite(lambda rows: rows.append({**rows[0], "feedback_id": 1}))),
            ("identificadores", lambda: rewrite(lambda rows: rows[0].update(session_id="outra"))),
        ):
            with self.subTest(name):
                shutil.rmtree(self.dir)
                shutil.copytree(pristine, self.dir)
                damage()
                self.assertEqual(self.cli("validate", str(self.dir)), 0)
                for stored in ("quality_report.json", "metadata.json"):
                    block = self.json_at(stored)["force_feedback"]
                    self.assertEqual(block["status"], "compromised")
                    self.assertIsNone(block["events_observed"])
                    self.assertTrue(block["failures"])


class BoundedWindowTest(unittest.TestCase):
    def test_equal_pts_do_not_grow_the_window(self) -> None:
        frame = next(_synthetic(1)[0])
        for step, limit in ((0, 1), (1, 1000)):
            timing = FrameTiming(60)
            for index in range(20_000):
                timing.add(replace(frame, pts_ns=index * step))
            self.assertLessEqual(len(timing._window), limit)
        self.assertEqual(timing.zero_intervals, 0)


class ProductionCycleTest(SessionTestCase):
    """Ciclo completo com configs/recorder_default.json e limites de produção, sem folgas."""

    def setUp(self) -> None:
        super().setUp()
        patcher = mock.patch.dict(config_module.PRODUCTION_BOUNDS, PRODUCTION)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_v14_cycle_from_pending_to_eligible(self) -> None:
        default, _capture = cli.load_config(cli.DEFAULT_CONFIG)
        config = replace(default, session_id="t1", duration_s=3.0,
                         storage=replace(default.storage, sessions_root=str(self.root)))
        hooks = {n: (lambda v=n: self.device.push(axis_batch(1000 + v))) for n in range(5, 170, 5)}
        source = lambda sid, **_kw: Source(self.captures, sid)  # noqa: E731

        def paced(paths):
            self.captures.append(PacedCapture(paths, hooks=hooks))
            return self.captures[-1]

        outcome = self.session(
            config=config, capture_factory=paced, frame_source_factory=source).run()
        directory = self.root / "t1"
        report = validator.validate_session(directory, frame_source_factory=source)
        self.assertEqual(outcome.state, SessionState.COMPLETED, report["rejection_reasons"])
        self.assertEqual(report["structural_reasons"], [])
        self.assertEqual(report["quality_reasons"], [])
        self.assertEqual(report["thresholds"], asdict(ValidationConfig()))
        self.assertEqual(report["technical_status"], "approved")
        self.assertEqual(report["rejection_reasons"], ["semantic_review_pending"])
        self.assertFalse(self.json("metadata.json")["eligible_for_training"])
        self.assertEqual(self.json("metadata.json")["schema_version"], "1.4")

        (directory / "annotations.jsonl").write_text(json.dumps({
            "type": "review", "session_id": "t1", "status": "approved", "origin": "manual",
            "content_digest": report["semantic"]["content_digest"]}) + "\n")
        final = validator.validate_session(directory, frame_source_factory=source)
        validator.publish_verdict(directory, final)
        self.assertTrue(final["eligible_for_training"], final["rejection_reasons"])
        self.assertTrue(self.json("metadata.json")["eligible_for_training"])


if __name__ == "__main__":
    unittest.main()
