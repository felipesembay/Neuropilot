"""Regressões do I4-A-R1: reproduções dos achados A1–A6 da auditoria independente."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import sys
import threading
import unittest

from evdev import ecodes

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from neuropilot.recorder.config import ClockSamplingConfig, ControllerConfig
from neuropilot.recorder.contracts import (
    clock_sample_from_json_line,
    clock_sample_to_json_line,
    evaluate_session_eligibility,
)
from neuropilot.recorder.controller import (
    ActionRecord,
    ControllerShutdownError,
    PhysicalControllerRecorder,
)
from neuropilot.recorder.integrity import IntegrityLedger
from neuropilot.recorder.sync import (
    ClockMapper,
    ClockPairSample,
    RawVideoFrame,
    SyncMetrics,
    build_frame_records,
    synchronize_stream,
)
from test_controller_recorder import FakeClock, FakeInputDevice, make_ev
from test_i4a import MONO0, S, convert, drop_and_resync, make_recorder, pair

STATE_FIELDS = tuple(
    f"{axis}{suffix}"
    for axis in ("throttle", "yaw", "pitch", "roll")
    for suffix in ("", "_raw", "_updated_ns")
)


def eligibility(metrics, evidence, consumed=True):
    return evaluate_session_eligibility(
        sync_metrics=metrics, stream_consumed_fully=consumed, capture_integrity=evidence
    )


def synced(records, capture_ns):
    frames = list(build_frame_records([
        RawVideoFrame("s1", 0, source_pts_raw=capture_ns // 1000, source_clock="CLOCK_MONOTONIC")
    ]))
    metrics = SyncMetrics()
    return list(synchronize_stream(frames, records, metrics=metrics)), metrics


class GatedDevice(FakeInputDevice):
    """read() entrega SYN_DROPPED somente quando o teste libera a barreira."""

    def __init__(self, event) -> None:
        super().__init__()
        self.reading = threading.Event()
        self.release = threading.Event()
        self._event = event

    def read(self):
        if self._event is None:
            raise BlockingIOError(11, "no events")
        self.reading.set()
        self.release.wait(10)
        event, self._event = self._event, None
        return [] if event is None else [event]


class A1ShutdownTest(unittest.TestCase):
    def start_blocked(self):
        clock = FakeClock(start_ns=MONO0)
        device = GatedDevice(make_ev(MONO0 + 1_000_000, ecodes.EV_SYN, ecodes.SYN_DROPPED, 0))
        rec = PhysicalControllerRecorder(
            ControllerConfig(session_id="s1"), clock_ns_fn=clock, use_selector=False
        )
        rec._device = device
        rec.discovered = object()
        rec._read_and_commit_initial_state()
        self.addCleanup(self.finish, rec, device)
        rec.start()
        self.assertTrue(device.reading.wait(5))
        return rec, device

    def finish(self, rec, device) -> None:
        device.release.set()
        rec.close()
        for thread in (rec._event_thread, rec._snapshot_thread):
            self.assertFalse(thread.is_alive())

    def test_timeout_fails_loudly_and_blocks_eligibility_forever(self) -> None:
        rec, device = self.start_blocked()
        self.assertFalse(eligibility(SyncMetrics(), rec.stats()["integrity"]).eligible)
        with self.assertRaises(ControllerShutdownError):
            rec.stop(timeout=0.05)
        self.assertTrue(rec.stop_requested)
        self.assertFalse(rec.stop_confirmed)

        samples, metrics = synced(rec.drain_records(), MONO0 + 2_000_000)  # diagnóstico
        self.assertTrue(samples[0].valid)
        verdict = eligibility(metrics, rec.stats()["integrity"])
        self.assertIn("capture_producers_not_stopped", verdict.reasons)
        self.assertIn("capture_shutdown_timeout", verdict.reasons)

        with self.assertRaises(ControllerShutdownError):
            rec.close()  # não libera recursos de um produtor ativo
        self.assertFalse(device.closed)

        device.release.set()
        rec.stop(timeout=5)
        self.assertTrue(rec.stop_confirmed)
        late = rec.drain_records()
        self.assertIn("syn_dropped", [r.record_subtype for r in late])
        verdict = eligibility(SyncMetrics(), rec.stats()["integrity"])
        self.assertFalse(verdict.eligible)
        self.assertIn("capture_shutdown_timeout", verdict.reasons)

    def test_normal_stop_is_confirmed_and_eligible(self) -> None:
        rec, device = self.start_blocked()
        device._event = None
        device.release.set()
        rec.stop(timeout=5)
        self.assertTrue(rec.stop_confirmed)
        self.assertNotIn("shutdown_timeout", rec.integrity.counts_by_type())
        self.assertFalse(rec._event_thread.is_alive() or rec._snapshot_thread.is_alive())


class FailingDevice(FakeInputDevice):
    """read() lança erro inesperado (não OSError) quando o teste libera a barreira."""

    def __init__(self) -> None:
        super().__init__()
        self.fail = threading.Event()
        self.closed_by_recorder = False

    def read(self):
        if self.fail.is_set():
            raise RuntimeError("falha injetada")
        raise BlockingIOError(11, "no events")

    def close(self) -> None:
        self.closed_by_recorder = True
        super().close()


class A1BProducerFailureTest(unittest.TestCase):
    def make(self, **config):
        device = FailingDevice()
        rec = PhysicalControllerRecorder(
            ControllerConfig(session_id="s1", **config), use_selector=False
        )
        rec._device = device
        rec.discovered = object()
        rec._read_and_commit_initial_state()
        self.addCleanup(rec.close)
        return rec, device

    def join_producers(self, rec) -> None:
        """Os dois terminam sem que o teste chame stop()."""
        for thread in (rec._event_thread, rec._snapshot_thread):
            thread.join(5)
            self.assertFalse(thread.is_alive())

    def assert_rejected(self, rec, producer, exception_type) -> None:
        failure = rec.producer_failures[producer]
        self.assertEqual(failure["producer"], producer)
        self.assertEqual(failure["exception_type"], exception_type)
        self.assertIs(type(failure["timestamp_ns"]), int)
        self.assertGreater(failure["timestamp_ns"], 0)
        for _ in range(2):  # repetir o encerramento não restaura a elegibilidade
            rec.stop()
            rec.close()
            self.assertEqual(rec.termination_status, "producer_failed")
            evidence = rec.stats()["integrity"]
            self.assertTrue(evidence["producers_stopped"])
            self.assertNotIn("shutdown_timeout", evidence["counts_by_type"])
            verdict = eligibility(SyncMetrics(), evidence)
            self.assertFalse(verdict.eligible)
            self.assertIn("capture_producer_failure", verdict.reasons)

    def test_event_producer_exception(self) -> None:
        rec, device = self.make()
        with self.assertLogs("neuropilot.recorder.controller", "ERROR"):
            rec.start()
            self.assertEqual(rec.termination_status, "running")
            device.fail.set()
            self.join_producers(rec)
        self.assertTrue(rec.stop_requested)
        self.assertFalse(rec.current_state_snapshot()[2])
        self.assertEqual(rec.termination_status, "shutdown_pending")
        self.assertTrue(rec.drain_records())
        self.assert_rejected(rec, "events", "RuntimeError")
        self.assertTrue(device.closed_by_recorder)

    def test_snapshot_producer_exception(self) -> None:
        rec, device = self.make()

        def explode(**_kwargs):
            raise ValueError("falha injetada")

        rec.step_snapshot_schedule = explode
        with self.assertLogs("neuropilot.recorder.controller", "ERROR"):
            rec.start()
            self.join_producers(rec)
        self.assertTrue(rec.drain_records())
        self.assert_rejected(rec, "snapshots", "ValueError")
        self.assertTrue(device.closed_by_recorder)

    def test_evidence_survives_saturated_queues_and_ledger(self) -> None:
        rec, device = self.make(queue_maxsize=1, max_critical_records=1)
        rec.integrity = IntegrityLedger(max_initial_events=1)
        rec.integrity.record("queue_overflow")  # única vaga de evidência já ocupada
        rec._emit_critical(rec.queue.queue[0])  # fila cheia: ocupa o canal crítico
        self.assertTrue(rec.queue.full())
        self.assertEqual(len(rec._critical_records), 1)
        with self.assertLogs("neuropilot.recorder.controller", "ERROR"):
            device.fail.set()
            rec.start()
            self.join_producers(rec)
        self.assertEqual(
            [e["reason"] for e in rec.stats()["integrity"]["initial_events"]], ["queue_overflow"]
        )
        self.assert_rejected(rec, "events", "RuntimeError")

    def test_normal_shutdown_has_no_false_positive(self) -> None:
        rec, _device = self.make()
        self.assertEqual(rec.termination_status, "not_started")
        rec.start()
        rec.stop()
        rec.close()
        self.assertEqual(rec.termination_status, "stopped")
        self.assertEqual(rec.producer_failures, {})
        self.assertTrue(eligibility(SyncMetrics(), rec.stats()["integrity"]).eligible)


class A2ClockLimitTest(unittest.TestCase):
    def test_limits_above_contract_are_rejected(self) -> None:
        for bad in (
            {"max_conversion_uncertainty_ns": 2_000_001},
            {"max_conversion_uncertainty_ns": 3_000_000},
            {"max_extrapolation_ns": 5 * S + 1},
            {"max_extrapolation_ns": 6 * S},
            {"max_extrapolation_ns": float("nan")},
        ):
            with self.subTest(bad):
                with self.assertRaises(ValueError):
                    ClockMapper([pair(0)], **bad)
                with self.assertRaises(ValueError):
                    ClockMapper.from_config([pair(0)], ClockSamplingConfig(**bad))

    def test_exact_and_stricter_limits_are_accepted(self) -> None:
        for limits in ((2_000_000, 5 * S), (1_000_000, S)):
            unc, extrap = limits
            kwargs = {"max_conversion_uncertainty_ns": unc, "max_extrapolation_ns": extrap}
            direct = ClockMapper([pair(0)], **kwargs)
            configured = ClockMapper.from_config([pair(0)], ClockSamplingConfig(**kwargs))
            for mapper in (direct, configured):
                self.assertTrue(convert(mapper, extrap)[2])
                self.assertFalse(convert(mapper, extrap + 1)[2])
        ClockMapper([pair(0)], max_interpolation_gap_ns=10 * S)  # interpolação segue configurável


class A3CriticalChannelTest(unittest.TestCase):
    def test_disconnect_respects_capacity_and_counts_exactly(self) -> None:
        rec, clock = make_recorder(queue_maxsize=1, max_critical_records=256)
        for _ in range(128):
            drop_and_resync(rec, clock)
        self.assertEqual(len(rec._critical_records), 256)
        first = rec._critical_records[0]
        rec._handle_disconnect(OSError(19, "gone"))
        self.assertEqual(len(rec._critical_records), 256)
        self.assertIs(rec._critical_records[0], first)
        self.assertEqual(rec.stats()["critical_records_dropped_count"], 1)

        records = rec.drain_records()
        subtypes = [r.record_subtype for r in records]
        self.assertEqual(subtypes.count("disconnect"), 1)
        self.assertEqual(
            [r.event_value for r in records if r.record_subtype == "queue_overflow"], [1]
        )
        ids = [r.action_id for r in records]
        self.assertEqual(ids, sorted(set(ids)))
        self.assertEqual(rec.drain_records(), [])

    def test_concurrent_producers_and_consumer_never_exceed_capacity(self) -> None:
        rec, _ = make_recorder(queue_maxsize=1, max_critical_records=8)
        template = rec.queue.queue[0]
        drained, peak = [], []

        def produce():
            for i in range(500):
                rec._emit_critical(template)
                peak.append(len(rec._critical_records))

        producers = [threading.Thread(target=produce) for _ in range(4)]
        for thread in producers:
            thread.start()
        while any(t.is_alive() for t in producers):
            drained += rec.drain_records()
        for thread in producers:
            thread.join(5)
        drained += rec.drain_records()
        self.assertLessEqual(max(peak), 8)
        delivered = sum(r.record_subtype == "initial_snapshot" for r in drained) - 1
        lost = sum(r.event_value for r in drained if r.record_subtype == "queue_overflow")
        self.assertEqual(delivered + lost, 2000)


class A4MissingStateTest(unittest.TestCase):
    def uninitialized(self, **config):
        clock = FakeClock(start_ns=MONO0)
        rec = PhysicalControllerRecorder(
            ControllerConfig(session_id="s1", **config), clock_ns_fn=clock, use_selector=False
        )
        return rec, clock

    def assert_no_state(self, record) -> None:
        self.assertFalse(record.state_valid)
        for name in STATE_FIELDS:
            self.assertIsNone(getattr(record, name), name)

    def test_markers_before_initialization_carry_no_values(self) -> None:
        rec, clock = self.uninitialized(queue_maxsize=1)
        rec.process_input_event(
            make_ev(clock.now_ns, ecodes.EV_SYN, ecodes.SYN_DROPPED, 0), received_ns=clock.now_ns
        )
        rec.step_snapshot_schedule(base_ns=MONO0, slot_index=0, now_ns=MONO0 + 10_000_000)
        rec._handle_disconnect(OSError(19, "gone"))
        records = rec.drain_records()
        self.assertEqual(
            {r.record_subtype for r in records}, {"syn_dropped", "disconnect", "queue_overflow"}
        )
        for record in records:
            self.assert_no_state(record)
        samples, metrics = synced(records, MONO0 + 50_000_000)
        self.assertFalse(samples[0].valid)
        self.assertIsNone(samples[0].throttle)
        self.assertFalse(metrics.session_valid)

    def test_valid_record_requires_complete_state(self) -> None:
        rec, _ = make_recorder()
        record = rec.drain_records()[0]
        self.assertTrue(record.state_valid)
        fields = {name: getattr(record, name) for name in ActionRecord.__dataclass_fields__}
        for name in STATE_FIELDS:
            with self.assertRaises(ValueError):
                ActionRecord(**{**fields, name: None})


class A5EligibilityTest(unittest.TestCase):
    def evidence(self, events=0, cap=100):
        ledger = IntegrityLedger(cap)
        for _ in range(events):
            ledger.record("syn_dropped")
        return {"producers_stopped": True, **ledger.to_dict()}

    def test_clean_documented_and_truncated_evidence(self) -> None:
        self.assertTrue(eligibility(SyncMetrics(), self.evidence()).eligible)
        for evidence in (self.evidence(1), self.evidence(10, cap=2)):
            self.assertEqual(
                eligibility(SyncMetrics(), evidence).reasons, ("capture_syn_dropped",)
            )

    def test_malformed_or_contradictory_evidence_is_rejected(self) -> None:
        clean, lost = self.evidence(), self.evidence(1)
        missing = copy.deepcopy(clean)
        del missing["unrecoverable_integrity_loss"]
        cases = [
            missing,
            {**lost, "unrecoverable_integrity_loss": None},
            {**clean, "unrecoverable_integrity_loss": 0},
            {**lost, "unrecoverable_integrity_loss": False},
            {**clean, "total": 1},
            {**clean, "counts_by_type": {"syn_dropped": 1}},
            {**lost, "total": 2},
            {**lost, "initial_events": []},
            {**clean, "truncated": True},
            {**clean, "producers_stopped": None},
            [],
        ]
        for evidence in cases:
            with self.subTest(evidence=evidence):
                self.assertFalse(eligibility(SyncMetrics(), evidence).eligible)

    def test_shutdown_sync_and_consumption_evidence(self) -> None:
        clean = self.evidence()
        self.assertFalse(eligibility(SyncMetrics(), {**clean, "producers_stopped": False}).eligible)
        self.assertFalse(eligibility(SyncMetrics(), clean, consumed=None).eligible)
        forged = SyncMetrics(session_valid=True, unrecoverable_integrity_loss=True)
        self.assertFalse(eligibility(forged, clean).eligible)


class A6JsonlTest(unittest.TestCase):
    def line(self, **override) -> str:
        data = {"mono_before_ns": 1, "real_ns": 1_797_000_000_000_000_001, "mono_after_ns": 2}
        data.update(override)
        return json.dumps(data)

    def test_large_and_boundary_integers_round_trip(self) -> None:
        for real in (2**53 + 1, 1_797_000_000_000_000_001, 2**63 - 1, -(2**63)):
            sample = ClockPairSample(1, real, 2)
            self.assertEqual(clock_sample_from_json_line(clock_sample_to_json_line(sample)), sample)

    def test_non_integers_and_out_of_range_are_rejected(self) -> None:
        bad = [
            self.line().replace("000000001,", "000000001.0,"),
            self.line(real_ns=1.5),
            self.line(real_ns=True),
            self.line(real_ns="5"),
            self.line(real_ns=None),
            self.line(real_ns=2**63),
            self.line(real_ns=-(2**63) - 1),
            '{"mono_before_ns": 1, "mono_after_ns": 2}',
            "[1, 2, 3]",
            "{",
        ]
        for line in bad:
            with self.subTest(line=line), self.assertRaises(ValueError):
                clock_sample_from_json_line(line)
        with self.assertRaises(ValueError):
            clock_sample_to_json_line(ClockPairSample(1, 1.0, 2))


class R101ClockParameterTest(unittest.TestCase):
    def test_invalid_ppm_values_are_rejected(self) -> None:
        nan, inf = float("nan"), float("inf")
        common = (-1000, -1, nan, inf, -inf, 1.0, True, False, "10", None)
        for name, values in (
            ("max_gradual_drift_ppm", common + (-100, 101, 10_000)),
            ("unmodeled_slew_ppm", common),
        ):
            for value in values:
                with self.subTest(name=name, value=value):
                    with self.assertRaises(ValueError):
                        ClockMapper([pair(0), pair(S)], **{name: value})
                    if name == "max_gradual_drift_ppm":  # único dos dois na configuração
                        with self.assertRaises(ValueError):
                            ClockMapper.from_config([pair(0)], ClockSamplingConfig(**{name: value}))

    def test_uncertainty_boundary_and_stricter_values(self) -> None:
        for bracket, ok in ((2_000_000, True), (2_000_001, False)):
            samples = [pair(0, bracket_ns=bracket)]  # amostra única: incerteza = bracket
            for mapper in (
                ClockMapper(samples),
                ClockMapper.from_config(samples, ClockSamplingConfig()),
            ):
                _, unc, reliable, _ = convert(mapper, 0)
                self.assertEqual(reliable, ok)
                self.assertEqual(unc, bracket)
        strict = ClockSamplingConfig(max_gradual_drift_ppm=0)
        for mapper in (
            ClockMapper([pair(0)], max_gradual_drift_ppm=0),
            ClockMapper.from_config([pair(0)], strict),
        ):
            self.assertEqual(convert(mapper, S)[1:3], (0, True))

    def test_large_slew_and_invalid_arithmetic_fail_closed(self) -> None:
        for slew, reason in ((10**9, "clock_uncertainty_exceeded"), (10**30, "clock_arithmetic_invalid")):
            _, unc, reliable, got = convert(
                ClockMapper([pair(0), pair(S)], unmodeled_slew_ppm=slew), S // 2
            )
            self.assertEqual((reliable, got), (False, reason))
            self.assertIs(type(unc), int)
            self.assertTrue(0 <= unc <= 2**63 - 1)
        mapper = ClockMapper([pair(0)])
        for bad in (float("nan"), -1):
            mapper._convert = lambda _real, value=bad: (MONO0, value, True, None)
            self.assertEqual(
                convert(mapper, 0)[1:], (2**63 - 1, False, "clock_arithmetic_invalid")
            )


class ResyncDevice(FakeInputDevice):
    """Entrega SYN_DROPPED + SYN_REPORT uma vez; absinfo() bloqueia quando armado."""

    def __init__(self) -> None:
        super().__init__()
        self.armed = False
        self.querying = threading.Event()
        self.release = threading.Event()
        self._events = [
            make_ev(MONO0, ecodes.EV_SYN, ecodes.SYN_DROPPED, 0),
            make_ev(MONO0, ecodes.EV_SYN, ecodes.SYN_REPORT, 0),
        ]

    def read(self):
        if not (self.armed and self._events):
            raise BlockingIOError(11, "no events")
        events, self._events = self._events, []
        return events

    def absinfo(self, axis_num):
        if self.armed:
            self.querying.set()
            self.release.wait(10)
        return super().absinfo(axis_num)


class R102ResyncRaceTest(unittest.TestCase):
    def start_in_resync(self, fail_snapshots):
        device = ResyncDevice()
        rec = PhysicalControllerRecorder(ControllerConfig(session_id="s1"), use_selector=False)
        rec._device = device
        rec.discovered = object()
        rec._read_and_commit_initial_state()
        fail = threading.Event()

        def scheduled(**kwargs):
            if fail_snapshots and fail.wait(10):
                raise ValueError("falha injetada")
            return kwargs["slot_index"] + 1

        rec.step_snapshot_schedule = scheduled
        self.addCleanup(rec.close)
        self.addCleanup(device.release.set)
        self.addCleanup(fail.set)
        device.armed = True
        rec.start()
        self.assertTrue(device.querying.wait(5))
        return rec, device, fail

    def resyncs(self, records):
        return [r for r in records if r.record_subtype == "resync_snapshot"]

    def test_pending_resync_cannot_revive_state_after_terminal_failure(self) -> None:
        rec, device, fail = self.start_in_resync(fail_snapshots=True)
        with self.assertLogs("neuropilot.recorder.controller", "ERROR"):
            fail.set()
            rec._snapshot_thread.join(5)
            self.assertFalse(rec._snapshot_thread.is_alive())
        device.release.set()
        rec._event_thread.join(5)
        rec.stop()

        self.assertEqual(rec.termination_status, "producer_failed")
        self.assertFalse(rec.current_state_snapshot()[2])
        records = rec.drain_records()
        self.assertEqual(self.resyncs(records), [])
        self.assertIn("syn_dropped", [r.record_subtype for r in records])
        stats = rec.stats()
        self.assertEqual(stats["resync_snapshots_count"], 0)
        counts = stats["integrity"]["counts_by_type"]
        self.assertEqual((counts["producer_failure"], counts["syn_dropped"]), (1, 1))
        self.assertFalse(eligibility(SyncMetrics(), stats["integrity"]).eligible)

    def test_isolated_syn_dropped_still_resyncs(self) -> None:
        rec, device, _fail = self.start_in_resync(fail_snapshots=False)
        device.release.set()
        records = []
        for _ in range(500):
            records.extend(rec.drain_records())
            if self.resyncs(records):
                break
            threading.Event().wait(0.01)
        rec.stop()
        self.assertEqual([r.state_valid for r in self.resyncs(records)], [True])
        self.assertTrue(rec.current_state_snapshot()[2])
        self.assertEqual(rec.termination_status, "stopped")


if __name__ == "__main__":
    unittest.main()
