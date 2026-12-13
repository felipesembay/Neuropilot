"""Testes de regressão do I4-A (ClockMapper, limites, rejeição persistente, contrato)."""

from __future__ import annotations

from pathlib import Path
import sys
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
from neuropilot.recorder.controller import PhysicalControllerRecorder
from neuropilot.recorder.sync import (
    ClockMapper,
    ClockPairSample,
    RawVideoFrame,
    SyncConfig,
    SyncMetrics,
    build_frame_records,
    synchronize_stream,
)
from test_controller_recorder import FakeClock, FakeInputDevice, make_ev

S = 1_000_000_000
MONO0 = 100 * S
OFF = 1_797_000_000 * S


def pair(t_ns: int, step_ns: int = 0, bracket_ns: int = 0) -> ClockPairSample:
    """Amostra em MONO0+t com offset OFF+step e bracket simétrico."""
    mid = MONO0 + t_ns
    return ClockPairSample(mid - bracket_ns, mid + OFF + step_ns, mid + bracket_ns)


def convert(mapper: ClockMapper, t_ns: int):
    return mapper.realtime_to_monotonic_ns_detailed(MONO0 + OFF + t_ns)


class ClockLimitsTest(unittest.TestCase):
    def test_reaudit_adversarial_gaps_are_rejected(self) -> None:
        for gap_s, step_ms in ((60, 5), (600, 50), (3600, 300)):
            with self.subTest(gap_s=gap_s):
                mapper = ClockMapper([pair(0), pair(gap_s * S, step_ms * 1_000_000)])
                _, _, reliable, reason = convert(mapper, gap_s * S // 2)
                self.assertFalse(reliable)
                self.assertEqual(reason, "clock_interpolation_gap_exceeded")
                self.assertTrue(mapper.summary.sample_gap_exceeded)

    def test_interpolation_limit_is_inclusive(self) -> None:
        exact = ClockMapper([pair(0), pair(5 * S)])
        self.assertTrue(convert(exact, 2 * S)[2])
        over = ClockMapper([pair(0), pair(5 * S + 1)])
        self.assertEqual(convert(over, 2 * S)[3], "clock_interpolation_gap_exceeded")

    def test_gap_only_affects_its_own_interval(self) -> None:
        mapper = ClockMapper([pair(0), pair(S), pair(61 * S), pair(62 * S)])
        self.assertTrue(convert(mapper, S // 2)[2])
        self.assertFalse(convert(mapper, 30 * S)[2])
        self.assertTrue(convert(mapper, 61 * S + S // 2)[2])

    def test_extrapolation_limit_is_inclusive_on_both_sides(self) -> None:
        mapper = ClockMapper([pair(0), pair(S)])
        for edge, beyond in ((-5 * S, -5 * S - 1), (6 * S, 6 * S + 1)):
            self.assertTrue(convert(mapper, edge)[2])
            self.assertEqual(convert(mapper, beyond)[3], "clock_extrapolation_exceeded")

    def test_gradual_drift_at_regular_intervals_is_accepted(self) -> None:
        # 100 ppm = 100 us por segundo, amostrado a 1 Hz
        mapper = ClockMapper([pair(i * S, i * 100_000) for i in range(601)])
        self.assertTrue(mapper.summary.reliable)
        self.assertFalse(mapper.summary.sample_gap_exceeded)
        mono, _, reliable, _ = mapper.realtime_to_monotonic_ns_detailed(
            MONO0 + OFF + 300 * S + S // 2 + 300 * 100_000 + 50_000
        )
        self.assertTrue(reliable)
        self.assertLessEqual(abs(mono - (MONO0 + 300 * S + S // 2)), 1_000)

    def test_final_uncertainty_above_limit_is_unreliable(self) -> None:
        # bracket de 1,8 ms é aceito, mas 5 s de extrapolação somam 0,5 ms -> 2,3 ms
        mapper = ClockMapper([pair(0, bracket_ns=1_800_000), pair(S, bracket_ns=1_800_000)])
        self.assertTrue(convert(mapper, S // 2)[2])
        _, unc, reliable, reason = convert(mapper, 6 * S)
        self.assertEqual(unc, 2_300_000)
        self.assertFalse(reliable)
        self.assertEqual(reason, "clock_uncertainty_exceeded")

    def test_final_uncertainty_exact_limit_is_accepted(self) -> None:
        mapper = ClockMapper([pair(0, bracket_ns=1_500_000)])
        self.assertEqual(convert(mapper, 5 * S)[1:3], (2_000_000, True))

    def test_from_config_and_jsonl_round_trip(self) -> None:
        samples = [pair(0, bracket_ns=500), pair(10 * S)]
        restored = [clock_sample_from_json_line(clock_sample_to_json_line(s)) for s in samples]
        self.assertEqual(restored, samples)
        cfg = ClockSamplingConfig(max_interpolation_gap_ns=10 * S)
        self.assertTrue(convert(ClockMapper.from_config(restored, cfg), 5 * S)[2])


def make_recorder(**config):
    clock = FakeClock(start_ns=MONO0)
    device = FakeInputDevice()
    rec = PhysicalControllerRecorder(
        ControllerConfig(session_id="s1", **config), clock_ns_fn=clock, use_selector=False
    )
    rec._device = device
    rec._read_and_commit_initial_state()
    return rec, clock


def drop_and_resync(rec, clock) -> None:
    clock.now_ns += 10_000_000
    rec.process_input_event(
        make_ev(clock.now_ns, ecodes.EV_SYN, ecodes.SYN_DROPPED, 0), received_ns=clock.now_ns
    )
    clock.now_ns += 10_000_000
    rec.process_input_event(
        make_ev(clock.now_ns, ecodes.EV_SYN, ecodes.SYN_REPORT, 0), received_ns=clock.now_ns
    )


class BoundedIntegrityTest(unittest.TestCase):
    def test_critical_channel_saturation_is_bounded_and_visible(self) -> None:
        rec, clock = make_recorder(queue_maxsize=1, max_critical_records=4)
        for _ in range(20):
            drop_and_resync(rec, clock)
            self.assertLessEqual(len(rec._critical_records), 4)
        stats = rec.stats()
        self.assertEqual(stats["critical_records_dropped_count"], 36)
        self.assertEqual(
            stats["integrity"]["counts_by_type"],
            {"syn_dropped": 20, "critical_channel_saturated": 36},
        )
        records = rec.drain_records()
        markers = [r for r in records if r.record_subtype == "queue_overflow"]
        self.assertEqual(sum(r.event_value for r in markers), 36)
        m = SyncMetrics()
        list(synchronize_stream([], records, metrics=m))
        self.assertFalse(m.session_valid)

    def test_disconnect_is_retained_when_critical_channel_is_full(self) -> None:
        rec, clock = make_recorder(queue_maxsize=1, max_critical_records=1)
        drop_and_resync(rec, clock)
        rec._handle_disconnect(OSError(19, "No such device"))
        self.assertIn("disconnect", [r.record_subtype for r in rec.drain_records()])

    def test_metrics_diagnostics_are_bounded_without_hiding_failures(self) -> None:
        m = SyncMetrics(max_integrity_events=3)
        for i in range(1000):
            m.reject_session("a", {"i": i})
        m.reject_session("b", {"reason": "inner"})
        summary = m.summary_dict()
        self.assertEqual([e["i"] for e in m.integrity_loss_events], [0, 1, 2])
        self.assertEqual(summary["integrity_loss_events_count"], 1001)
        self.assertEqual(summary["integrity_loss_counts_by_type"], {"a": 1000, "b": 1})
        self.assertTrue(summary["integrity_loss_events_truncated"])
        self.assertEqual(summary["session_rejection_reasons"], ["a", "b"])

    def test_rejection_cannot_be_reverted(self) -> None:
        m = SyncMetrics()
        m.reject_session("x")
        with self.assertRaises(AttributeError):
            m.session_valid = True
        with self.assertRaises(AttributeError):
            m.unrecoverable_integrity_loss = False
        self.assertFalse(m.session_valid)

    def test_syn_dropped_with_resync_recovers_control_but_rejects_session(self) -> None:
        rec, clock = make_recorder()
        drop_and_resync(rec, clock)
        self.assertTrue(rec.current_state_snapshot()[2])  # operação recuperada
        records = rec.drain_records()
        self.assertTrue(rec.stats()["integrity"]["unrecoverable_integrity_loss"])
        frames = list(build_frame_records([
            RawVideoFrame(
                "s1", 0, source_pts_raw=(clock.now_ns + 1_000_000) // 1000,
                source_clock="CLOCK_MONOTONIC",
            )
        ]))
        for mode in ("physical_event_time", "availability_time"):
            with self.subTest(mode=mode):
                m = SyncMetrics()
                samples = list(synchronize_stream(
                    frames, records, config=SyncConfig(alignment_mode=mode), metrics=m
                ))
                self.assertTrue(samples[0].valid)  # linha válida, sessão inelegível
                self.assertFalse(m.session_valid)
                self.assertIn("syn_dropped_detected", m.session_rejection_reasons)
                result = evaluate_session_eligibility(
                    sync_metrics=m, stream_consumed_fully=True,
                    capture_integrity=rec.stats()["integrity"],
                )
                self.assertFalse(result.eligible)

    def test_eligibility_requires_complete_evidence(self) -> None:
        rec, _ = make_recorder()
        clean = rec.stats()["integrity"]
        ok = evaluate_session_eligibility(
            sync_metrics=SyncMetrics(), stream_consumed_fully=True, capture_integrity=clean
        )
        self.assertTrue(ok.eligible)
        for kwargs in (
            {"sync_metrics": None, "stream_consumed_fully": True, "capture_integrity": clean},
            {"sync_metrics": SyncMetrics(), "stream_consumed_fully": False, "capture_integrity": clean},
            {"sync_metrics": SyncMetrics(), "stream_consumed_fully": True, "capture_integrity": None},
        ):
            self.assertFalse(evaluate_session_eligibility(**kwargs).eligible)

    def test_tail_overflow_is_visible_even_without_drain_records(self) -> None:
        rec, clock = make_recorder(queue_maxsize=1)
        rec.step_snapshot_schedule(base_ns=MONO0, slot_index=0, now_ns=clock.now_ns + 10_000_000)
        rec.drain_queue()  # uso incorreto: o indicador persistente ainda reprova
        self.assertTrue(rec.stats()["integrity"]["unrecoverable_integrity_loss"])


if __name__ == "__main__":
    unittest.main()
