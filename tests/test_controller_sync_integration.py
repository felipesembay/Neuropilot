"""Testes de integração controller.py -> sync.py (Etapa 03 — I3-R1).

Consome exclusivamente ActionRecords efetivamente produzidos por PhysicalControllerRecorder
(com dispositivo simulado) dentro de synchronize_stream(), validando a compatibilidade
real entre produtor e consumidor sob cenários adversariais.
"""

from __future__ import annotations

import errno
from pathlib import Path
import sys
import time
import unittest

from evdev import ecodes

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from neuropilot.recorder.config import ControllerConfig, RAW_MAX, RAW_MIN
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


def _fake_ioctl(_fd: int, _req: int, _arg: bytes) -> int:
    return 0


class TestControllerToSyncIntegration(unittest.TestCase):
    def test_live_concurrency_events_buttons_and_prolonged_hold(self) -> None:
        """Fluxo real multi-thread: eventos simultâneos + botões + retenção > horizonte + snapshots 120 Hz."""
        # Dispositivo simulado entrega lotes somente quando o relógio monotônico real atingir seu timestamp
        class TimedFakeInputDevice(FakeInputDevice):
            def __init__(self, timed_batches):
                super().__init__()
                self._timed = list(timed_batches)

            def read(self):
                if not self._timed:
                    raise BlockingIOError(errno.EAGAIN, "no events")
                now = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
                due_ts, batch = self._timed[0]
                if now < due_ts:
                    raise BlockingIOError(errno.EAGAIN, "not yet due")
                self._timed.pop(0)
                return batch

        start_mono = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
        timed_batches = [
            # Movimento simultâneo de throttle + yaw em +20ms
            (
                start_mono + 20_000_000,
                [
                    make_ev(start_mono + 20_000_000, ecodes.EV_ABS, ecodes.ABS_Y, RAW_MIN),
                    make_ev(start_mono + 20_000_000, ecodes.EV_ABS, ecodes.ABS_X, 20000),
                    make_ev(start_mono + 20_000_000, ecodes.EV_SYN, ecodes.SYN_REPORT, 0),
                ],
            ),
            # Pressiona botão com sticks parados em +60ms (P1-2)
            (
                start_mono + 60_000_000,
                [
                    make_ev(start_mono + 60_000_000, ecodes.EV_KEY, ecodes.BTN_SOUTH, 1),
                    make_ev(start_mono + 60_000_000, ecodes.EV_SYN, ecodes.SYN_REPORT, 0),
                ],
            ),
            # Solta botão com sticks parados em +100ms (P1-2)
            (
                start_mono + 100_000_000,
                [
                    make_ev(start_mono + 100_000_000, ecodes.EV_KEY, ecodes.BTN_SOUTH, 0),
                    make_ev(start_mono + 100_000_000, ecodes.EV_SYN, ecodes.SYN_REPORT, 0),
                ],
            ),
        ]
        dev = TimedFakeInputDevice(timed_batches)
        cfg = ControllerConfig(session_id="integ_live", snapshot_hz=120, queue_maxsize=4096)
        rec = PhysicalControllerRecorder(
            cfg,
            device_paths_fn=lambda: [dev.path],
            open_device_fn=lambda _p: dev,
            ioctl_fn=_fake_ioctl,
            use_selector=False,
        )

        # Usa horizonte curto (100 ms) para provar retenção > horizonte sem depender de sleep longo
        with rec:
            time.sleep(0.35)
        actions = rec.drain_records()
        self.assertGreater(len(actions), 25)

        t0 = actions[0].timestamp_ns
        t1 = actions[-1].timestamp_ns
        # Gera frames a 60 Hz sobre o intervalo efetivamente gravado
        raw_frames = []
        fid = 0
        t_cur = t0 + 10_000_000
        while t_cur <= t1:
            raw_frames.append(
                RawVideoFrame("integ_live", fid, source_pts_raw=t_cur // 1000, source_clock="CLOCK_MONOTONIC")
            )
            fid += 1
            t_cur += 16_667_000
        frames = list(build_frame_records(raw_frames))

        m = SyncMetrics()
        samples = list(
            synchronize_stream(
                frames,
                actions,
                config=SyncConfig(reorder_horizon_ns=100_000_000),
                metrics=m,
            )
        )
        self.assertGreater(len(samples), 10)
        self.assertTrue(m.session_valid, f"Sessão rejeitada: {m.session_rejection_reasons}")
        self.assertEqual(m.future_state_rejections, 0)
        self.assertEqual(m.future_action_violations, 0)
        self.assertEqual(m.invalid_samples, 0)
        # Últimos frames mantêm throttle=1.0 mesmo após botões e retenção > horizonte
        self.assertAlmostEqual(samples[-1].throttle, 1.0, places=5)
        self.assertEqual(samples[-1].yaw_raw, 20000)

    def test_syn_dropped_resync_and_incremental_disconnect_controller_to_sync(self) -> None:
        """Fluxo determinístico controller -> sync: normal -> SYN_DROPPED -> resync -> disconnect."""
        clock = FakeClock(1_000_000_000_000)
        dev = FakeInputDevice()
        cfg = ControllerConfig(session_id="integ_drop", snapshot_hz=120)
        rec = PhysicalControllerRecorder(
            cfg,
            device_paths_fn=lambda: [dev.path],
            open_device_fn=lambda _p: dev,
            ioctl_fn=_fake_ioctl,
            clock_ns_fn=clock,
            use_selector=False,
        )
        rec.open()  # t = 0 ms (initial_snapshot, throttle=32767 -> 0.0)
        base = clock.now_ns

        # t = 10 ms: movimento válido para throttle=1.0
        clock.advance_ns(10_000_000)
        rec.process_input_event(make_ev(clock.now_ns, ecodes.EV_ABS, ecodes.ABS_Y, RAW_MIN), received_ns=clock.now_ns)
        rec.process_input_event(make_ev(clock.now_ns, ecodes.EV_SYN, ecodes.SYN_REPORT, 0), received_ns=clock.now_ns)

        # t = 20 ms: SYN_DROPPED
        clock.advance_ns(10_000_000)
        rec.process_input_event(make_ev(clock.now_ns, ecodes.EV_SYN, ecodes.SYN_DROPPED, 0), received_ns=clock.now_ns)

        # t = 25 ms: snapshot periódico durante invalidação (carrega state_valid=False)
        clock.advance_ns(5_000_000)
        rec.step_snapshot_schedule(base_ns=base, slot_index=3, now_ns=None)

        # t = 40 ms: SYN_REPORT fecha drop e ressincroniza via absinfo (throttle=0 -> ~0.5)
        dev._abs_values[ecodes.ABS_Y] = 0
        clock.advance_ns(15_000_000)
        rec.process_input_event(make_ev(clock.now_ns, ecodes.EV_SYN, ecodes.SYN_REPORT, 0), received_ns=clock.now_ns)

        # t = 60 ms: desconexão física ENODEV (emite record_subtype='disconnect' diretamente no fluxo)
        clock.advance_ns(20_000_000)
        dev._batches = [OSError(errno.ENODEV, "No such device")]
        rec._read_available_events()

        actions = rec.drain_records()
        rec.close()

        frames = list(
            build_frame_records(
                [
                    RawVideoFrame("integ_drop", 0, source_pts_raw=(base + 12_000_000) // 1000, source_clock="CLOCK_MONOTONIC"),
                    RawVideoFrame("integ_drop", 1, source_pts_raw=(base + 28_000_000) // 1000, source_clock="CLOCK_MONOTONIC"),
                    RawVideoFrame("integ_drop", 2, source_pts_raw=(base + 45_000_000) // 1000, source_clock="CLOCK_MONOTONIC"),
                    RawVideoFrame("integ_drop", 3, source_pts_raw=(base + 65_000_000) // 1000, source_clock="CLOCK_MONOTONIC"),
                ]
            )
        )
        m = SyncMetrics()
        # Note: NÃO passamos disconnect_ns fora de banda — sync detecta incrementalmente pelo registro!
        samples = list(synchronize_stream(frames, actions, metrics=m))
        self.assertTrue(samples[0].valid)
        self.assertEqual(samples[0].throttle, 1.0)

        self.assertFalse(samples[1].valid)
        self.assertEqual(samples[1].invalid_reason, "syn_dropped_invalidation")
        self.assertIsNone(samples[1].throttle)

        self.assertTrue(samples[2].valid)
        self.assertEqual(samples[2].throttle_raw, 0)

        self.assertFalse(samples[3].valid)
        self.assertEqual(samples[3].invalid_reason, "controller_disconnected")
        self.assertIsNone(samples[3].throttle)

    def test_overflow_from_controller_propagates_and_rejects_sync_session(self) -> None:
        """Fila saturada no controller.py propaga overflow para sync.py e rejeita a sessão."""
        clock = FakeClock(2_000_000_000_000)
        dev = FakeInputDevice()
        cfg = ControllerConfig(session_id="integ_ov", queue_maxsize=2)
        rec = PhysicalControllerRecorder(
            cfg,
            device_paths_fn=lambda: [dev.path],
            open_device_fn=lambda _p: dev,
            ioctl_fn=_fake_ioctl,
            clock_ns_fn=clock,
            use_selector=False,
        )
        rec.open()
        base = clock.now_ns

        # Envia 3 eventos em fila de tamanho 2 (1 já ocupado por initial_snapshot -> 2 perdidos!)
        clock.advance_ns(5_000_000)
        t = clock.now_ns
        rec.process_input_event(make_ev(t, ecodes.EV_ABS, ecodes.ABS_X, 1000), received_ns=t)
        rec.process_input_event(make_ev(t, ecodes.EV_ABS, ecodes.ABS_Y, 0), received_ns=t)
        rec.process_input_event(make_ev(t, ecodes.EV_ABS, ecodes.ABS_RX, 2000), received_ns=t)
        rec.process_input_event(make_ev(t, ecodes.EV_SYN, ecodes.SYN_REPORT, 0), received_ns=t)

        actions = rec.drain_records()
        rec.close()

        frames = list(
            build_frame_records(
                [
                    RawVideoFrame("integ_ov", 0, source_pts_raw=(base + 2_000_000) // 1000, source_clock="CLOCK_MONOTONIC"),
                    RawVideoFrame("integ_ov", 1, source_pts_raw=(base + 10_000_000) // 1000, source_clock="CLOCK_MONOTONIC"),
                ]
            )
        )
        m = SyncMetrics()
        samples = list(synchronize_stream(frames, actions, metrics=m))
        self.assertFalse(m.session_valid)
        self.assertTrue(m.unrecoverable_integrity_loss)
        self.assertGreaterEqual(m.overflow_markers_seen, 1)
        self.assertFalse(samples[1].valid)

    def test_clock_mapper_and_spurious_frame_with_controller_output(self) -> None:
        """Integra ClockMapper (deriva 10 ppm + bracket 100 ms) + frame espúrio + controller.py."""
        offset = 1_797_000_000_000_000_000
        base = 3_000_000_000_000
        clock = FakeClock(base)
        dev = FakeInputDevice()
        cfg = ControllerConfig(session_id="integ_clk", snapshot_hz=120)
        rec = PhysicalControllerRecorder(
            cfg,
            device_paths_fn=lambda: [dev.path],
            open_device_fn=lambda _p: dev,
            ioctl_fn=_fake_ioctl,
            clock_ns_fn=clock,
            use_selector=False,
        )
        rec.open()
        clock.advance_ns(20_000_000)
        rec.process_input_event(make_ev(clock.now_ns, ecodes.EV_ABS, ecodes.ABS_X, 15000), received_ns=clock.now_ns)
        rec.process_input_event(make_ev(clock.now_ns, ecodes.EV_SYN, ecodes.SYN_REPORT, 0), received_ns=clock.now_ns)
        actions = rec.drain_records()
        rec.close()

        # Amostras de relógio: [0s, 1s] limpo (10 ppm), [1s, 2s] contaminado por bracket de 100ms em 2s
        mapper = ClockMapper(
            [
                ClockPairSample(base, base + offset, base + 1_000),
                ClockPairSample(base + 1_000_000_000, base + 1_000_000_000 + offset + 10_000, base + 1_000_001_000),
                ClockPairSample(base + 2_000_000_000, base + 2_100_000_000 + offset + 20_000, base + 2_200_000_000),
            ]
        )
        raw_frames = [
            # Frame 0 válido em +10ms (intervalo limpo [0s, 1s])
            RawVideoFrame("integ_clk", 0, source_pts_raw=(base + offset + 10_000_000) // 1000, source_clock="CLOCK_REALTIME"),
            # Frame 1 inválido em +1.5s (toca bracket de 100ms) -> não deve avançar ponteiros!
            RawVideoFrame("integ_clk", 1, source_pts_raw=(base + offset + 1_500_000_000) // 1000, source_clock="CLOCK_REALTIME"),
            # Frame 2 válido em +25ms (intervalo limpo [0s, 1s])
            RawVideoFrame("integ_clk", 2, source_pts_raw=(base + offset + 25_000_000) // 1000, source_clock="CLOCK_REALTIME"),
        ]
        frames = list(build_frame_records(raw_frames, clock_mapper=mapper))
        self.assertTrue(frames[0].valid)
        self.assertFalse(frames[1].valid)
        self.assertEqual(frames[1].clock_reason, "clock_bracket_uncertainty_exceeded")
        self.assertTrue(frames[2].valid)

        m = SyncMetrics()
        samples = list(synchronize_stream(frames, actions, metrics=m))
        self.assertTrue(samples[0].valid)
        self.assertEqual(samples[0].yaw_raw, 120)
        self.assertFalse(samples[1].valid)
        self.assertIsNone(samples[1].yaw)
        self.assertTrue(samples[2].valid)
        self.assertEqual(samples[2].yaw_raw, 15000)


if __name__ == "__main__":
    unittest.main()
