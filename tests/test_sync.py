"""Testes unitários determinísticos do módulo sync.py (Etapa 03 — I3).

Cobre os 22 cenários exigidos para a sincronização temporal causal sem depender
do simulador FPV nem do controle físico.
"""

from __future__ import annotations

from pathlib import Path
import sys
import time
import unittest

from evdev import ecodes

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from neuropilot.recorder.config import ControllerCalibration, RAW_MAX, RAW_MIN
from neuropilot.recorder.controller import ActionRecord
from neuropilot.recorder.sync import (
    ClockMapper,
    ClockPairSample,
    FrameRecord,
    RawVideoFrame,
    SyncConfig,
    SyncMetrics,
    build_frame_records,
    synchronize_stream,
    ticks_to_ns,
)

CAL = ControllerCalibration()
SID = "session_sync_test"


def make_frame(
    frame_id: int,
    capture_ns: int,
    *,
    pts_ns: int | None = None,
    session_id: str = SID,
    raw_checksum: str | None = None,
    duplicate_frame: bool = False,
    gap_detected: bool = False,
    clock_reliable: bool = True,
    timestamp_regression: bool = False,
    valid: bool = True,
    invalid_reason: str | None = None,
) -> FrameRecord:
    p_ns = capture_ns if pts_ns is None else pts_ns
    return FrameRecord(
        session_id=session_id,
        frame_id=frame_id,
        capture_ns=capture_ns,
        pts_ns=p_ns,
        valid=valid,
        source_pts_raw=capture_ns // 1000,
        source_time_base_num=1,
        source_time_base_den=1_000_000,
        source_clock="CLOCK_MONOTONIC",
        source_timestamp_ns=capture_ns,
        pts_raw=p_ns // 1000,
        pts_time_base_num=1,
        pts_time_base_den=1_000_000,
        conversion_uncertainty_ns=0,
        clock_reliable=clock_reliable,
        frame_interval_ns=None,
        duplicate_frame=duplicate_frame,
        gap_detected=gap_detected,
        timestamp_regression=timestamp_regression,
        raw_checksum=raw_checksum,
        invalid_reason=invalid_reason,
    )


def make_action(
    action_id: int,
    ts_ns: int,
    *,
    record_type: str = "snapshot",
    record_subtype: str = "periodic_snapshot",
    throttle_raw: int = RAW_MAX,
    yaw_raw: int = 120,
    pitch_raw: int = -1,
    roll_raw: int = -557,
    received_ns: int | None = None,
    updated_ns: int | None = None,
    axis_updated: dict[str, int] | None = None,
    state_valid: bool = True,
    syn_group_id: int = 0,
    event_type: int | None = None,
    event_code: int | None = None,
    event_value: int | None = None,
    session_id: str = SID,
    invalid_reason: str | None = None,
    syn_group_end: bool | None = None,
) -> ActionRecord:
    raw = {
        "throttle": throttle_raw,
        "yaw": yaw_raw,
        "pitch": pitch_raw,
        "roll": roll_raw,
    }
    norm = CAL.normalize_all(raw)
    upd_default = ts_ns if updated_ns is None else updated_ns
    upd = {ax: upd_default for ax in raw}
    if axis_updated:
        upd.update(axis_updated)
    is_event = record_type == "event"
    rx = ts_ns if received_ns is None else received_ns
    return ActionRecord(
        session_id=session_id,
        action_id=action_id,
        timestamp_ns=ts_ns,
        record_type=record_type,
        record_subtype=record_subtype,
        event_type=event_type if is_event else None,
        event_code=event_code if is_event else None,
        event_value=event_value if is_event else None,
        throttle_raw=throttle_raw,
        yaw_raw=yaw_raw,
        pitch_raw=pitch_raw,
        roll_raw=roll_raw,
        throttle=norm["throttle"],
        yaw=norm["yaw"],
        pitch=norm["pitch"],
        roll=norm["roll"],
        kernel_timestamp_ns=ts_ns if is_event else None,
        received_ns=rx,
        snapshot_timestamp_ns=None if is_event else ts_ns,
        throttle_updated_ns=upd["throttle"],
        yaw_updated_ns=upd["yaw"],
        pitch_updated_ns=upd["pitch"],
        roll_updated_ns=upd["roll"],
        state_valid=state_valid,
        syn_group_id=syn_group_id,
        invalid_reason=invalid_reason,
        syn_group_end=syn_group_end,
    )


class TestSynchronization(unittest.TestCase):
    # 1. Associação causal em condições normais
    def test_01_causal_association_normal(self) -> None:
        base = 10_000_000_000
        actions = [
            make_action(0, base, record_subtype="initial_snapshot", throttle_raw=RAW_MAX),
            make_action(
                1, base + 10_000_000, record_type="event", record_subtype="axis_event",
                throttle_raw=0, syn_group_id=1, event_type=ecodes.EV_ABS, event_code=ecodes.ABS_Y, event_value=0,
            ),
            make_action(
                2, base + 30_000_000, record_type="event", record_subtype="axis_event",
                throttle_raw=RAW_MIN, syn_group_id=2, event_type=ecodes.EV_ABS, event_code=ecodes.ABS_Y, event_value=RAW_MIN,
            ),
        ]
        frames = [
            make_frame(0, base + 5_000_000),
            make_frame(1, base + 20_000_000),
            make_frame(2, base + 35_000_000),
        ]
        m = SyncMetrics()
        samples = list(synchronize_stream(frames, actions, metrics=m))
        self.assertEqual([s.action_id for s in samples], [0, 1, 2])
        self.assertEqual([s.delta_ns for s in samples], [-5_000_000, -10_000_000, -5_000_000])
        self.assertAlmostEqual(samples[0].throttle, 0.0, places=6)
        self.assertAlmostEqual(samples[1].throttle, 32767 / 65535, places=4)
        self.assertAlmostEqual(samples[2].throttle, 1.0, places=6)
        self.assertTrue(all(s.valid for s in samples))
        self.assertEqual(m.future_action_violations, 0)

    # 2. Frames a 60 Hz e snapshots a 120 Hz
    def test_02_frames_60hz_and_snapshots_120hz(self) -> None:
        base = 20_000_000_000
        actions = [make_action(0, base, record_subtype="initial_snapshot")]
        for k in range(1, 121):
            t_s = base + (k * 1_000_000_000) // 120
            actions.append(make_action(k, t_s, record_subtype="periodic_snapshot", updated_ns=base))
        frames = [
            make_frame(i, base + (i * 1_000_000_000) // 60 + 2_000_000)
            for i in range(60)
        ]
        samples = list(synchronize_stream(frames, actions))
        self.assertEqual(len(samples), 60)
        self.assertTrue(all(s.valid for s in samples))
        self.assertTrue(all(s.delta_ns <= 0 for s in samples))
        # A 120 Hz, idade do último snapshot é sempre <= 8,334 ms
        self.assertTrue(all(s.control_age_ms <= 8.334 for s in samples))

    # 3. Frequências irregulares e jitter
    def test_03_irregular_frequencies_and_jitter(self) -> None:
        base = 30_000_000_000
        snap_offsets_ms = [0.0, 9.4, 16.1, 25.8, 34.2, 41.9, 55.0]
        frame_offsets_ms = [1.2, 19.7, 34.0, 52.3, 60.5]
        actions = [
            make_action(
                idx,
                base + round(ms * 1_000_000),
                record_subtype="initial_snapshot" if idx == 0 else "periodic_snapshot",
                yaw_raw=120 + idx * 1000,
            )
            for idx, ms in enumerate(snap_offsets_ms)
        ]
        frames = [make_frame(i, base + round(ms * 1_000_000)) for i, ms in enumerate(frame_offsets_ms)]
        samples = list(synchronize_stream(frames, actions))
        self.assertEqual([s.action_id for s in samples], [0, 2, 3, 5, 6])
        self.assertTrue(all(s.valid and s.delta_ns <= 0 for s in samples))

    # 4. Eventos nativos entre snapshots
    def test_04_native_events_between_snapshots(self) -> None:
        base = 40_000_000_000
        actions = [
            make_action(0, base, record_subtype="initial_snapshot", yaw_raw=120),
            make_action(
                1, base + 4_000_000, record_type="event", record_subtype="axis_event",
                yaw_raw=16000, syn_group_id=1, event_type=ecodes.EV_ABS, event_code=ecodes.ABS_X, event_value=16000,
            ),
            make_action(2, base + 8_333_333, record_subtype="periodic_snapshot", yaw_raw=16000, updated_ns=base + 4_000_000, syn_group_id=1),
        ]
        frames = [
            make_frame(0, base + 2_000_000),  # antes do evento -> initial_snapshot
            make_frame(1, base + 6_000_000),  # entre evento e snapshot -> evento nativo!
            make_frame(2, base + 9_000_000),  # após snapshot -> periodic_snapshot
        ]
        samples = list(synchronize_stream(frames, actions))
        self.assertEqual([s.action_id for s in samples], [0, 1, 2])
        self.assertEqual(samples[1].action_record_type, "event")
        self.assertEqual(samples[1].action_record_subtype, "syn_report_group")
        self.assertEqual(samples[1].yaw_raw, 16000)
        self.assertEqual(samples[1].delta_ns, -2_000_000)

    # 5. Ausência de estado inicial
    def test_05_missing_initial_state_no_zero_fill(self) -> None:
        base = 50_000_000_000
        actions = [
            make_action(0, base + 20_000_000, record_subtype="initial_snapshot", throttle_raw=0),
        ]
        frames = [
            make_frame(0, base + 5_000_000),
            make_frame(1, base + 19_999_999),
            make_frame(2, base + 20_000_000),
        ]
        samples = list(synchronize_stream(frames, actions))
        for s in samples[:2]:
            self.assertFalse(s.valid)
            self.assertEqual(s.invalid_reason, "no_control_state")
            self.assertIsNone(s.action_id)
            self.assertIsNone(s.action_ns)
            self.assertIsNone(s.delta_ns)
            self.assertIsNone(s.throttle)
            self.assertIsNone(s.yaw)
            self.assertIsNone(s.pitch)
            self.assertIsNone(s.roll)
            self.assertIsNone(s.throttle_raw)
        self.assertTrue(samples[2].valid)
        self.assertEqual(samples[2].action_id, 0)

    # 6. Timestamps exatamente iguais
    def test_06_exact_equal_timestamps(self) -> None:
        t = 60_000_000_000
        actions = [make_action(0, t, record_subtype="initial_snapshot", roll_raw=32767)]
        frames = [make_frame(0, t)]
        samples = list(synchronize_stream(frames, actions))
        self.assertTrue(samples[0].valid)
        self.assertEqual(samples[0].delta_ns, 0)
        self.assertEqual(samples[0].control_age_ms, 0.0)
        self.assertEqual(samples[0].roll_raw, 32767)

    # 7. Múltiplos eventos com timestamps iguais (determinismo por action_id)
    def test_07_multiple_events_same_timestamp_deterministic_action_id(self) -> None:
        t = 70_000_000_000
        actions = [
            make_action(0, t - 10_000_000, record_subtype="initial_snapshot", yaw_raw=120),
            make_action(1, t, record_type="event", record_subtype="axis_event", yaw_raw=1000, syn_group_id=1),
            make_action(2, t, record_type="event", record_subtype="axis_event", yaw_raw=2000, syn_group_id=2),
            make_action(3, t, record_type="event", record_subtype="axis_event", yaw_raw=3000, syn_group_id=3),
        ]
        frames = [make_frame(0, t)]
        samples = list(synchronize_stream(frames, actions))
        self.assertEqual(samples[0].action_id, 3)
        self.assertEqual(samples[0].yaw_raw, 3000)

    # 8. Consolidação atômica de múltiplos eixos (incluindo SYN_REPORT com T1 < T2 e snapshot intercalado)
    def test_08_atomic_syn_report_consolidation_and_interleaving(self) -> None:
        base = 80_000_000_000
        # Grupo syn_group_id=1 tem dois eixos com T1=base+10ms e T2=base+12ms,
        # além de um periodic_snapshot intercalado entre os dois eventos do grupo.
        actions = [
            make_action(0, base, record_subtype="initial_snapshot", throttle_raw=RAW_MAX, yaw_raw=120),
            make_action(
                1, base + 10_000_000, record_type="event", record_subtype="axis_event",
                throttle_raw=RAW_MIN, yaw_raw=32767, syn_group_id=1,
                event_type=ecodes.EV_ABS, event_code=ecodes.ABS_Y, event_value=RAW_MIN,
            ),
            # Snapshot periódico emitido pela outra thread no meio da entrega do grupo 1
            make_action(
                2, base + 10_500_000, record_type="snapshot", record_subtype="periodic_snapshot",
                throttle_raw=RAW_MAX, yaw_raw=120, updated_ns=base, syn_group_id=0,
            ),
            make_action(
                3, base + 12_000_000, record_type="event", record_subtype="axis_event",
                throttle_raw=RAW_MIN, yaw_raw=32767, syn_group_id=1,
                event_type=ecodes.EV_ABS, event_code=ecodes.ABS_X, event_value=32767,
            ),
        ]
        frames = [
            # Em base+11ms (entre T1=10ms e T2=12ms), NÃO pode vazar o grupo consolidado de T2=12ms!
            make_frame(0, base + 11_000_000),
            # Em base+12ms, o grupo consolidado completo (action_id=3) entra atomicamente!
            make_frame(1, base + 12_000_000),
        ]
        samples = list(synchronize_stream(frames, actions))
        self.assertEqual(samples[0].action_id, 2)
        self.assertEqual(samples[0].throttle_raw, RAW_MAX)
        self.assertEqual(samples[0].yaw_raw, 120)

        self.assertEqual(samples[1].action_id, 3)
        self.assertEqual(samples[1].action_ns, base + 12_000_000)
        self.assertEqual(samples[1].throttle_raw, RAW_MIN)
        self.assertEqual(samples[1].yaw_raw, 32767)

    # 9. Estado mantido por períodos prolongados (60 s sem eventos físicos, com snapshots 120 Hz)
    def test_09_state_held_for_prolonged_period_remains_valid(self) -> None:
        base = 90_000_000_000
        # 60 segundos sem nenhuma mudança física após initial_snapshot, apenas snapshots 120 Hz
        actions = [make_action(0, base, record_subtype="initial_snapshot", throttle_raw=0, updated_ns=base)]
        for k in range(1, 7201):
            t = base + (k * 1_000_000_000) // 120
            actions.append(make_action(k, t, record_subtype="periodic_snapshot", throttle_raw=0, updated_ns=base))

        frames = [
            make_frame(0, base + 10_000_000_000),  # 10 s
            make_frame(1, base + 59_500_000_000),  # 59,5 s
        ]
        samples = list(synchronize_stream(frames, actions))
        self.assertTrue(all(s.valid for s in samples))
        self.assertEqual(samples[1].throttle_raw, 0)
        # Idade do snapshot <= 9 ms, enquanto idade do último evento físico = 59500 ms (sem invalidar!)
        self.assertLessEqual(samples[1].control_age_ms, 9.0)
        self.assertAlmostEqual(samples[1].last_physical_event_age_ms, 59_500.0, places=2)

    # 10. Eventos recebidos com atraso (corrida entre kernel_timestamp_ns, snapshot e received_ns)
    def test_10_late_received_events_both_alignment_modes(self) -> None:
        base = 100_000_000_000
        # t=0: initial (throttle=0.0)
        # t=10.5ms: snapshot S1 criado antes da leitura de E1 -> carrega throttle=0.0 (updated_ns=0)
        # t=10.0ms (kernel): evento E1 (throttle=1.0), mas recebido no Python apenas em t=11.5ms!
        actions = [
            make_action(0, base, record_subtype="initial_snapshot", throttle_raw=RAW_MAX, updated_ns=base),
            make_action(
                1, base + 10_500_000, record_subtype="periodic_snapshot",
                throttle_raw=RAW_MAX, updated_ns=base, received_ns=base + 10_500_000,
            ),
            make_action(
                2, base + 10_000_000, record_type="event", record_subtype="axis_event",
                throttle_raw=RAW_MIN, updated_ns=base + 10_000_000, received_ns=base + 11_500_000,
                syn_group_id=1, event_type=ecodes.EV_ABS, event_code=ecodes.ABS_Y, event_value=RAW_MIN,
            ),
        ]
        # Frame em t=10.8ms (após kernel_ts=10.0ms e S1=10.5ms, antes de received_ns=11.5ms)
        frames = [make_frame(0, base + 10_800_000), make_frame(1, base + 12_000_000)]

        # Modo padrão offline ("physical_event_time"): S1 obsoleto NÃO reverte E1; sinaliza recebimento tardio
        m_phys = SyncMetrics()
        s_phys = list(
            synchronize_stream(frames, actions, config=SyncConfig(alignment_mode="physical_event_time"), metrics=m_phys)
        )
        self.assertEqual(s_phys[0].action_id, 2)
        self.assertEqual(s_phys[0].throttle, 1.0)
        self.assertEqual(s_phys[0].delta_ns, -800_000)
        self.assertTrue(s_phys[0].event_received_after_frame)
        self.assertEqual(m_phys.stale_snapshots_superseded, 1)
        self.assertEqual(m_phys.late_events_associated, 1)
        # S1 original não foi alterado retroativamente
        self.assertEqual(actions[1].throttle_raw, RAW_MAX)

        # Modo alternativo ("availability_time"): em t=10.8ms, E1 ainda não estava disponível (11.5ms) -> usa S1
        s_avail = list(
            synchronize_stream(frames, actions, config=SyncConfig(alignment_mode="availability_time"))
        )
        self.assertEqual(s_avail[0].action_id, 1)
        self.assertEqual(s_avail[0].throttle, 0.0)
        self.assertFalse(s_avail[0].event_received_after_frame)
        self.assertEqual(s_avail[1].action_id, 2)
        self.assertEqual(s_avail[1].throttle, 1.0)

    # 11. Regressões temporais (em frames e em ações)
    def test_11_timestamp_regressions_detected_and_handled(self) -> None:
        base = 110_000_000_000
        raw_frames = [
            RawVideoFrame(SID, 0, source_pts_raw=base // 1000, source_clock="CLOCK_MONOTONIC", pts_raw=0),
            RawVideoFrame(SID, 1, source_pts_raw=(base + 20_000_000) // 1000, source_clock="CLOCK_MONOTONIC", pts_raw=20_000),
            # Regressão de capture_ns (15 ms < 20 ms)
            RawVideoFrame(SID, 2, source_pts_raw=(base + 15_000_000) // 1000, source_clock="CLOCK_MONOTONIC", pts_raw=25_000),
            RawVideoFrame(SID, 3, source_pts_raw=(base + 35_000_000) // 1000, source_clock="CLOCK_MONOTONIC", pts_raw=35_000),
        ]
        frames = list(build_frame_records(raw_frames))
        self.assertTrue(frames[2].timestamp_regression)
        self.assertFalse(frames[2].valid)

        actions = [
            make_action(0, base, record_subtype="initial_snapshot"),
            make_action(1, base + 18_000_000, record_type="event", record_subtype="axis_event", syn_group_id=1),
            # Regressão em kernel_timestamp_ns (12 ms < 18 ms)
            make_action(2, base + 12_000_000, record_type="event", record_subtype="axis_event", syn_group_id=2),
            make_action(3, base + 30_000_000, record_subtype="periodic_snapshot"),
        ]
        m = SyncMetrics()
        samples = list(synchronize_stream(frames, actions, metrics=m))
        self.assertFalse(samples[2].valid)
        self.assertEqual(samples[2].invalid_reason, "frame_timestamp_regression")
        self.assertIsNone(samples[2].action_id)  # nunca associa ação futura (18ms > 15ms)
        self.assertEqual(m.frame_timestamp_regressions, 1)
        self.assertEqual(m.action_timestamp_regressions, 1)
        self.assertTrue(samples[3].valid)

    # 12. Frames duplicados (detecção via checksum pré-H.264)
    def test_12_duplicate_frames_detected_by_pre_encode_checksum(self) -> None:
        base = 120_000_000_000
        raw_frames = [
            RawVideoFrame(SID, 0, source_pts_raw=base // 1000, source_clock="CLOCK_MONOTONIC", raw_checksum="AAA"),
            RawVideoFrame(SID, 1, source_pts_raw=(base + 16_667_000) // 1000, source_clock="CLOCK_MONOTONIC", raw_checksum="AAA"),
            RawVideoFrame(SID, 2, source_pts_raw=(base + 33_334_000) // 1000, source_clock="CLOCK_MONOTONIC", raw_checksum="BBB"),
        ]
        frames = list(build_frame_records(raw_frames))
        actions = [make_action(0, base, record_subtype="initial_snapshot")]
        m = SyncMetrics()
        samples = list(synchronize_stream(frames, actions, metrics=m))
        self.assertEqual([s.duplicate_frame for s in samples], [False, True, False])
        self.assertEqual(m.duplicate_frames_count, 1)
        # Frame duplicado é sinalizado sem ser mascarado nem invalidado automaticamente
        self.assertTrue(all(s.valid for s in samples))

    # 13. Lacunas temporais (vídeo e controle)
    def test_13_temporal_gaps_video_and_control(self) -> None:
        base = 130_000_000_000
        raw_frames = [
            RawVideoFrame(SID, 0, source_pts_raw=base // 1000, source_clock="CLOCK_MONOTONIC"),
            # Lacuna de vídeo de 180 ms (> 100 ms)
            RawVideoFrame(SID, 1, source_pts_raw=(base + 180_000_000) // 1000, source_clock="CLOCK_MONOTONIC"),
            # Lacuna de controle > 250 ms em t=400 ms (sem snapshots desde t=0)
            RawVideoFrame(SID, 2, source_pts_raw=(base + 400_000_000) // 1000, source_clock="CLOCK_MONOTONIC"),
        ]
        frames = list(build_frame_records(raw_frames, max_frame_gap_ns=100_000_000))
        actions = [make_action(0, base, record_subtype="initial_snapshot")]
        m = SyncMetrics()
        samples = list(
            synchronize_stream(frames, actions, config=SyncConfig(max_control_age_ns=250_000_000), metrics=m)
        )
        self.assertTrue(samples[1].gap_detected)
        self.assertEqual(m.frame_gaps_count, 2)  # 180 ms e 220 ms
        self.assertTrue(samples[1].valid)        # 180 ms <= 250 ms
        self.assertFalse(samples[2].valid)       # 400 ms > 250 ms
        self.assertEqual(samples[2].invalid_reason, "control_age_exceeded")

    # 14. Deadlines perdidos nos snapshots a 120 Hz
    def test_14_missed_snapshot_deadlines(self) -> None:
        base = 140_000_000_000
        # Snapshot 0 em 0ms, deadlines perdidos, próximo snapshot só em 42ms (dentro da tolerância 250ms)
        actions = [
            make_action(0, base, record_subtype="initial_snapshot", yaw_raw=1000),
            make_action(1, base + 42_000_000, record_subtype="periodic_snapshot", yaw_raw=1000, updated_ns=base),
        ]
        frames = [
            make_frame(0, base + 16_667_000),
            make_frame(1, base + 33_334_000),
            make_frame(2, base + 50_000_000),
        ]
        samples = list(synchronize_stream(frames, actions))
        self.assertTrue(all(s.valid for s in samples))
        self.assertAlmostEqual(samples[1].control_age_ms, 33.334, places=3)
        self.assertAlmostEqual(samples[2].control_age_ms, 8.0, places=3)

    # 15 e 16. SYN_DROPPED, intervalo de invalidação sem reutilização e recuperação pós-ressincronização
    def test_15_16_syn_dropped_invalidation_and_resync_recovery(self) -> None:
        base = 150_000_000_000
        actions = [
            make_action(0, base, record_subtype="initial_snapshot", throttle_raw=0, syn_group_id=0),
            # SYN_DROPPED em 20ms -> abre invalidação
            make_action(
                1, base + 20_000_000, record_type="event", record_subtype="syn_dropped",
                state_valid=False, syn_group_id=0, event_type=ecodes.EV_SYN, event_code=ecodes.SYN_DROPPED, event_value=0,
            ),
            # Snapshot periódico durante drop (state_valid=False)
            make_action(2, base + 28_000_000, record_subtype="periodic_snapshot", state_valid=False, syn_group_id=0),
            # Mesmo se um periodic_snapshot anômalo chegasse com state_valid=True sem resync, não deve revalidar!
            make_action(3, base + 36_000_000, record_subtype="periodic_snapshot", state_valid=True, syn_group_id=0),
            # Ressincronização confiável em 50ms
            make_action(4, base + 50_000_000, record_subtype="resync_snapshot", throttle_raw=RAW_MIN, state_valid=True, syn_group_id=1),
            # Snapshot obsoleto (syn_group_id=0 < 1, state_valid=False) que cruzou a corrida em 50.05ms NÃO re-invalida!
            make_action(5, base + 50_050_000, record_subtype="periodic_snapshot", state_valid=False, syn_group_id=0),
            make_action(6, base + 58_000_000, record_subtype="periodic_snapshot", throttle_raw=RAW_MIN, state_valid=True, updated_ns=base + 50_000_000, syn_group_id=1),
        ]
        frames = [
            make_frame(0, base + 10_000_000),  # antes do drop -> válido
            make_frame(1, base + 25_000_000),  # durante drop -> inválido, sem reutilizar throttle_raw=0!
            make_frame(2, base + 40_000_000),  # ainda antes do resync -> inválido!
            make_frame(3, base + 52_000_000),  # após resync -> recuperado e válido!
            make_frame(4, base + 60_000_000),  # após snapshot pós-resync -> válido!
        ]
        samples = list(synchronize_stream(frames, actions))
        self.assertTrue(samples[0].valid)
        self.assertEqual(samples[0].throttle_raw, 0)

        for idx in (1, 2):
            self.assertFalse(samples[idx].valid)
            self.assertEqual(samples[idx].invalid_reason, "syn_dropped_invalidation")
            self.assertEqual(samples[idx].invalidation_action_id, 1)
            self.assertIsNone(samples[idx].throttle)
            self.assertIsNone(samples[idx].throttle_raw)

        self.assertTrue(samples[3].valid)
        self.assertEqual(samples[3].action_id, 4)
        self.assertEqual(samples[3].throttle, 1.0)
        self.assertTrue(samples[4].valid)
        self.assertEqual(samples[4].action_id, 6)

    # 17. Desconexão do dispositivo
    def test_17_controller_disconnect_invalidates_remaining_frames(self) -> None:
        base = 170_000_000_000
        actions = [
            make_action(0, base, record_subtype="initial_snapshot", yaw_raw=5000),
            make_action(1, base + 8_333_333, record_subtype="periodic_snapshot", yaw_raw=5000),
        ]
        frames = [
            make_frame(0, base + 10_000_000),
            make_frame(1, base + 20_000_000),  # exato disconnect_ns
            make_frame(2, base + 40_000_000),
        ]
        samples = list(synchronize_stream(frames, actions, disconnect_ns=base + 20_000_000))
        self.assertTrue(samples[0].valid)
        for s in samples[1:]:
            self.assertFalse(s.valid)
            self.assertEqual(s.invalid_reason, "controller_disconnected")
            self.assertIsNone(s.yaw)
            self.assertIsNone(s.action_id)

    # 18. Saltos na conversão entre relógios (CLOCK_REALTIME -> CLOCK_MONOTONIC)
    def test_18_clock_conversion_jump_detected_and_invalidates_frames(self) -> None:
        offset = 1_796_988_170_000_000_000
        mono0 = 100_000_000_000
        # Salto NTP de +50 ms entre amostra 1 e amostra 2
        clock_samples = [
            ClockPairSample(mono0, mono0 + offset, mono0 + 1_000),
            ClockPairSample(mono0 + 1_000_000_000, mono0 + 1_000_000_000 + offset, mono0 + 1_000_001_000),
            ClockPairSample(mono0 + 2_000_000_000, mono0 + 2_000_000_000 + offset + 50_000_000, mono0 + 2_000_001_000),
        ]
        mapper = ClockMapper(clock_samples)
        self.assertTrue(mapper.summary.clock_jump_detected)
        self.assertFalse(mapper.summary.reliable)
        self.assertEqual(mapper.summary.reason, "clock_offset_jump_exceeded")

        raw_frames = [
            RawVideoFrame(SID, 0, source_pts_raw=(mono0 + offset + 500_000_000) // 1000, source_clock="CLOCK_REALTIME"),
        ]
        frames = list(build_frame_records(raw_frames, clock_mapper=mapper))
        self.assertFalse(frames[0].clock_reliable)
        self.assertFalse(frames[0].valid)
        self.assertEqual(frames[0].invalid_reason, "clock_unreliable")

        actions = [make_action(0, mono0, record_subtype="initial_snapshot")]
        samples = list(synchronize_stream(frames, actions))
        self.assertFalse(samples[0].valid)
        self.assertEqual(samples[0].invalid_reason, "clock_unreliable")
        self.assertIsNone(samples[0].throttle)

    # 19. Prevenção de associação com informações futuras
    def test_19_never_associates_future_actions(self) -> None:
        base = 190_000_000_000
        # Só existem ações estritamente futuras
        actions = [
            make_action(0, base + 50_000_000, record_subtype="initial_snapshot", throttle_raw=RAW_MIN),
            make_action(1, base + 60_000_000, record_type="event", record_subtype="axis_event", throttle_raw=RAW_MAX, syn_group_id=1),
        ]
        frames = [make_frame(i, base + i * 10_000_000) for i in range(5)]  # 0..40 ms
        m = SyncMetrics()
        samples = list(synchronize_stream(frames, actions, metrics=m))
        self.assertTrue(all(not s.valid and s.action_id is None for s in samples))
        self.assertEqual(m.future_action_violations, 0)

    # 20. Reprodutibilidade dos resultados
    def test_20_deterministic_reproducibility(self) -> None:
        base = 200_000_000_000
        actions = [
            make_action(0, base, record_subtype="initial_snapshot", throttle_raw=RAW_MAX),
            make_action(1, base + 8_000_000, record_type="event", record_subtype="axis_event", throttle_raw=0, syn_group_id=1),
            make_action(2, base + 8_333_333, record_subtype="periodic_snapshot", throttle_raw=0, updated_ns=base + 8_000_000, syn_group_id=1),
            make_action(3, base + 16_000_000, record_type="event", record_subtype="axis_event", throttle_raw=RAW_MIN, syn_group_id=2),
        ]
        frames = [make_frame(i, base + i * 5_000_000) for i in range(6)]
        run1 = list(synchronize_stream(frames, actions))
        run2 = list(synchronize_stream(frames, actions))
        self.assertEqual(run1, run2)

    # 21. Precisão de timestamps em sessões longas (6 horas em epoch ~1.8e18 ns, sem perda float64)
    def test_21_long_session_integer_rational_precision(self) -> None:
        # Epoch típico de 2026 (~1.797e18 ns > 2^53, onde float64 perderia >= 256 ns!)
        offset_ns = 1_797_048_945_123_456_789
        mono_start = 50_000_000_000_000  # 50.000 s
        six_hours_ns = 6 * 3600 * 1_000_000_000

        samples_clk = [
            ClockPairSample(mono_start, mono_start + offset_ns, mono_start + 400),
            ClockPairSample(mono_start + six_hours_ns, mono_start + six_hours_ns + offset_ns, mono_start + six_hours_ns + 400),
        ]
        mapper = ClockMapper(samples_clk)
        self.assertTrue(mapper.summary.reliable)
        self.assertEqual(mapper.summary.offset_span_ns, 0)

        # Testa conversão exata no final de 6 horas com diferença de exatamente 1 microssegundo
        t_real_us_a = (mono_start + six_hours_ns + offset_ns) // 1000
        t_real_us_b = t_real_us_a + 1  # +1 us exato
        raw_frames = [
            RawVideoFrame(SID, 0, source_pts_raw=t_real_us_a, source_time_base_num=1, source_time_base_den=1_000_000, source_clock="CLOCK_REALTIME"),
            RawVideoFrame(SID, 1, source_pts_raw=t_real_us_b, source_time_base_num=1, source_time_base_den=1_000_000, source_clock="CLOCK_REALTIME"),
        ]
        frames = list(build_frame_records(raw_frames, clock_mapper=mapper))
        # Precisão exata de 1000 ns (float64 perderia bits baixos neste epoch!)
        self.assertEqual(frames[1].capture_ns - frames[0].capture_ns, 1000)

        # Verifica timebases não-decimais racionais (1/90000 e 1/15360)
        self.assertEqual(ticks_to_ns(90_000, 1, 90_000), 1_000_000_000)
        self.assertEqual(ticks_to_ns(15_360 * 3600 * 6, 1, 15_360), six_hours_ns)

    # 22. Escalabilidade com volume representativo (100.000 frames + 250.000 ações em streaming)
    def test_22_scalability_streaming_large_volume(self) -> None:
        n_frames = 100_000  # ~27,8 min @ 60 Hz
        n_snaps = 200_000   # ~27,8 min @ 120 Hz
        n_events = 50_000   # eventos nativos intercalados (total 250.000 ações)
        base = 500_000_000_000

        def frame_gen():
            for i in range(n_frames):
                t = base + (i * 1_000_000_000) // 60 + 1_000_000
                yield make_frame(i, t, pts_ns=(i * 1_000_000_000) // 60)

        def action_gen():
            aid = 0
            yield make_action(aid, base, record_subtype="initial_snapshot")
            aid += 1
            ev_group = 0
            for k in range(1, n_snaps):
                t_s = base + (k * 1_000_000_000) // 120
                if k % 4 == 0 and ev_group < n_events:
                    ev_group += 1
                    t_e = t_s - 2_000_000
                    yield make_action(
                        aid, t_e, record_type="event", record_subtype="axis_event",
                        yaw_raw=120 + (ev_group % 1000), syn_group_id=ev_group,
                        event_type=ecodes.EV_ABS, event_code=ecodes.ABS_X, event_value=120 + (ev_group % 1000),
                    )
                    aid += 1
                yield make_action(
                    aid, t_s, record_subtype="periodic_snapshot",
                    yaw_raw=120 + (ev_group % 1000), updated_ns=t_s, syn_group_id=ev_group,
                )
                aid += 1

        m = SyncMetrics()
        t0 = time.monotonic()
        count = 0
        max_delta = -10**18
        for s in synchronize_stream(frame_gen(), action_gen(), metrics=m, collect_distributions=False):
            count += 1
            if s.delta_ns is not None and s.delta_ns > max_delta:
                max_delta = s.delta_ns
        elapsed = time.monotonic() - t0

        self.assertEqual(count, n_frames)
        self.assertEqual(m.valid_samples, n_frames)
        self.assertEqual(m.invalid_samples, 0)
        self.assertEqual(m.future_action_violations, 0)
        self.assertLessEqual(max_delta, 0)
        # Deve processar 100k frames + 250k ações confortavelmente em poucos segundos (O(N+M))
        self.assertLess(elapsed, 15.0)

    # Extra: rejeição de cruzamento de fronteira de sessão
    def test_extra_cross_session_boundary_rejected(self) -> None:
        base = 600_000_000_000
        frames = [make_frame(0, base + 1_000_000, session_id="session_A")]
        actions = [make_action(0, base, record_subtype="initial_snapshot", session_id="session_B")]
        with self.assertRaises(ValueError):
            list(synchronize_stream(frames, actions))

    # --- Testes de regressão I3-R1 (achados P0, P1, P2, P3 da auditoria independente) ---

    def test_p0_1_sync_second_barrier_rejects_future_axis_snapshot_both_modes(self) -> None:
        base = 700_000_000_000
        # Snapshot em t=10ms mas carregando throttle_updated_ns=15ms (futuro!)
        actions = [
            make_action(0, base, record_subtype="initial_snapshot", throttle_raw=RAW_MAX, updated_ns=base, syn_group_end=True),
            make_action(
                1, base + 10_000_000, record_subtype="periodic_snapshot",
                throttle_raw=RAW_MIN, received_ns=base + 10_000_000,
                axis_updated={"throttle": base + 15_000_000}, syn_group_end=True,
            ),
        ]
        frames = [make_frame(0, base + 12_000_000)]

        for mode in ("physical_event_time", "availability_time"):
            m = SyncMetrics()
            samples = list(synchronize_stream(frames, actions, config=SyncConfig(alignment_mode=mode), metrics=m))
            self.assertFalse(samples[0].valid, f"Falhou no modo {mode}")
            self.assertEqual(samples[0].invalid_reason, "future_axis_timestamp_in_snapshot")
            self.assertIsNone(samples[0].throttle)
            self.assertEqual(m.future_state_rejections, 1)
            self.assertFalse(m.session_valid)

    def test_p1_1_last_syn_report_held_beyond_reorder_horizon(self) -> None:
        base = 710_000_000_000
        # Movimento em t=10ms seguido de 2 segundos (> 500ms horizonte!) de snapshots sem novos eventos físicos
        actions = [
            make_action(0, base, record_subtype="initial_snapshot", throttle_raw=RAW_MAX, updated_ns=base, syn_group_end=True),
            make_action(
                1, base + 10_000_000, record_type="event", record_subtype="axis_event",
                throttle_raw=RAW_MIN, updated_ns=base + 10_000_000, syn_group_id=1, syn_group_end=True,
                event_type=ecodes.EV_ABS, event_code=ecodes.ABS_Y, event_value=RAW_MIN,
            ),
        ]
        aid = 2
        for k in range(2, 242):
            t = base + (k * 1_000_000_000) // 120
            actions.append(
                make_action(
                    aid, t, record_subtype="periodic_snapshot",
                    throttle_raw=RAW_MIN, updated_ns=base + 10_000_000, syn_group_id=1, syn_group_end=True,
                )
            )
            aid += 1

        frames = [
            make_frame(0, base + 12_000_000),       # imediatamente após o movimento
            make_frame(1, base + 1_500_000_000),    # 1.5 s depois (> horizonte 500ms)
        ]
        m = SyncMetrics()
        samples = list(synchronize_stream(frames, actions, metrics=m))
        self.assertTrue(m.session_valid)
        self.assertEqual(m.action_timestamp_regressions, 0)
        self.assertTrue(all(s.valid for s in samples))
        self.assertEqual(samples[0].action_id, 1)
        self.assertEqual(samples[0].throttle, 1.0)
        self.assertEqual(samples[1].throttle, 1.0)

    def test_p1_2_buttons_do_not_invalidate_snapshots_with_stationary_sticks(self) -> None:
        base = 720_000_000_000
        actions = [
            make_action(0, base, record_subtype="initial_snapshot", throttle_raw=0, updated_ns=base, syn_group_end=True),
        ]
        aid = 1
        # 500 ms de snapshots, depois pressiona e solta botão (EV_KEY, other_event), depois +1.5 s de snapshots
        for k in range(1, 241):
            t = base + (k * 1_000_000_000) // 120
            if k == 60:
                actions.append(
                    make_action(
                        aid, t - 1_000_000, record_type="event", record_subtype="other_event",
                        throttle_raw=0, updated_ns=base, syn_group_id=1, syn_group_end=True,
                        event_type=ecodes.EV_KEY, event_code=ecodes.BTN_SOUTH, event_value=1,
                    )
                )
                aid += 1
            elif k == 90:
                actions.append(
                    make_action(
                        aid, t - 1_000_000, record_type="event", record_subtype="other_event",
                        throttle_raw=0, updated_ns=base, syn_group_id=2, syn_group_end=True,
                        event_type=ecodes.EV_KEY, event_code=ecodes.BTN_SOUTH, event_value=0,
                    )
                )
                aid += 1
            actions.append(
                make_action(
                    aid, t, record_subtype="periodic_snapshot",
                    throttle_raw=0, updated_ns=base, syn_group_id=2 if k >= 90 else (1 if k >= 60 else 0),
                    syn_group_end=True,
                )
            )
            aid += 1

        frames = [make_frame(i, base + (i * 1_000_000_000) // 60 + 2_000_000) for i in range(115)]
        m = SyncMetrics()
        samples = list(synchronize_stream(frames, actions, metrics=m))
        self.assertTrue(m.session_valid)
        self.assertEqual(m.stale_snapshots_superseded, 0)
        self.assertEqual(m.invalid_samples, 0)
        self.assertTrue(all(s.valid for s in samples))
        self.assertTrue(all(s.control_age_ms <= 9.0 for s in samples))

    def test_p1_3_late_invalidation_beyond_horizon_never_dropped_rejects_session(self) -> None:
        base = 730_000_000_000
        actions = [make_action(0, base, record_subtype="initial_snapshot", throttle_raw=0, syn_group_end=True)]
        aid = 1
        # Avança 1.0 s (> 500 ms horizonte) para forçar saída do heap
        for k in range(1, 121):
            t = base + (k * 1_000_000_000) // 120
            actions.append(make_action(aid, t, record_subtype="periodic_snapshot", throttle_raw=0, updated_ns=base, syn_group_end=True))
            aid += 1
        # SYN_DROPPED atrasado referente a t=200ms (já além do horizonte emitido!)
        actions.append(
            make_action(
                aid, base + 200_000_000, record_type="event", record_subtype="syn_dropped",
                state_valid=False, invalid_reason="syn_dropped_invalidation", syn_group_end=True,
                event_type=ecodes.EV_SYN, event_code=ecodes.SYN_DROPPED, event_value=0,
            )
        )
        aid += 1
        # Frame posterior em t=1.05 s deve observar a invalidação (não descartada!)
        frames = [
            make_frame(0, base + 300_000_000),
            make_frame(1, base + 1_050_000_000),
        ]
        m = SyncMetrics()
        samples = list(synchronize_stream(frames, actions, metrics=m))
        self.assertFalse(m.session_valid)
        self.assertTrue(m.unrecoverable_integrity_loss)
        self.assertIn("late_invalidation_beyond_horizon", m.session_rejection_reasons)
        # Frame posterior à detecção da invalidação também fica inválido
        self.assertFalse(samples[1].valid)
        self.assertIsNone(samples[1].throttle)

        # Também testa evento regular atrasado além do horizonte -> rejeita sessão explicitamente
        actions_ev = list(actions[:-1])
        actions_ev.append(
            make_action(
                aid - 1, base + 200_000_000, record_type="event", record_subtype="axis_event",
                throttle_raw=RAW_MIN, updated_ns=base + 200_000_000, syn_group_id=1, syn_group_end=True,
                event_type=ecodes.EV_ABS, event_code=ecodes.ABS_Y, event_value=RAW_MIN,
            )
        )
        m_ev = SyncMetrics()
        list(synchronize_stream(frames, actions_ev, metrics=m_ev))
        self.assertFalse(m_ev.session_valid)
        self.assertIn("event_exceeded_reorder_horizon", m_ev.session_rejection_reasons)

    def test_p2_1_overflow_marker_and_action_id_gap_reject_session(self) -> None:
        base = 740_000_000_000
        # Caso A: marcador explícito queue_overflow
        actions_ov = [
            make_action(0, base, record_subtype="initial_snapshot", throttle_raw=0, syn_group_end=True),
            make_action(
                1, base + 15_000_000, record_type="event", record_subtype="queue_overflow",
                state_valid=False, invalid_reason="queue_overflow", event_value=5, syn_group_end=True,
            ),
        ]
        frames = [make_frame(0, base + 5_000_000), make_frame(1, base + 20_000_000)]
        m_ov = SyncMetrics()
        s_ov = list(synchronize_stream(frames, actions_ov, metrics=m_ov))
        self.assertFalse(m_ov.session_valid)
        self.assertEqual(m_ov.overflow_markers_seen, 1)
        self.assertIn("queue_overflow_detected", m_ov.session_rejection_reasons)
        self.assertFalse(s_ov[1].valid)
        self.assertEqual(s_ov[1].invalid_reason, "queue_overflow")
        self.assertIsNone(s_ov[1].throttle)

        # Caso B: lacuna silenciosa de action_id (0, 1, 80 -> 78 registros perdidos)
        actions_gap = [
            make_action(0, base, record_subtype="initial_snapshot", throttle_raw=0, syn_group_end=True),
            make_action(1, base + 8_000_000, record_subtype="periodic_snapshot", throttle_raw=0, updated_ns=base, syn_group_end=True),
            make_action(80, base + 16_000_000, record_subtype="periodic_snapshot", throttle_raw=0, updated_ns=base, syn_group_end=True),
        ]
        m_gap = SyncMetrics()
        s_gap = list(synchronize_stream(frames, actions_gap, metrics=m_gap))
        self.assertFalse(m_gap.session_valid)
        self.assertEqual(m_gap.action_id_gaps_detected, 1)
        self.assertIn("action_id_gap_detected", m_gap.session_rejection_reasons)
        self.assertFalse(s_gap[1].valid)

    def test_p2_2_incremental_disconnect_cannot_be_restored(self) -> None:
        base = 750_000_000_000
        actions = [
            make_action(0, base, record_subtype="initial_snapshot", yaw_raw=5000, syn_group_end=True),
            make_action(
                1, base + 15_000_000, record_type="event", record_subtype="disconnect",
                state_valid=False, invalid_reason="controller_disconnected", syn_group_end=True,
            ),
            # Mesmo um snapshot ou resync espúrio após disconnect jamais pode restaurar validade
            make_action(2, base + 20_000_000, record_subtype="periodic_snapshot", yaw_raw=5000, state_valid=True, syn_group_end=True),
            make_action(3, base + 25_000_000, record_subtype="resync_snapshot", yaw_raw=5000, state_valid=True, syn_group_end=True),
        ]
        frames = [
            make_frame(0, base + 10_000_000),
            make_frame(1, base + 18_000_000),
            make_frame(2, base + 30_000_000),
        ]
        samples = list(synchronize_stream(frames, actions))
        self.assertTrue(samples[0].valid)
        for s in samples[1:]:
            self.assertFalse(s.valid)
            self.assertEqual(s.invalid_reason, "controller_disconnected")
            self.assertIsNone(s.yaw)

    def test_p2_3_invalid_samples_never_supply_training_targets(self) -> None:
        base = 760_000_000_000
        actions = [make_action(0, base, record_subtype="initial_snapshot", throttle_raw=RAW_MIN, syn_group_end=True)]
        frames = [make_frame(0, base + 400_000_000)]  # excede 250 ms
        samples = list(synchronize_stream(frames, actions, config=SyncConfig(max_control_age_ns=250_000_000)))
        self.assertFalse(samples[0].valid)
        self.assertEqual(samples[0].invalid_reason, "control_age_exceeded")
        # Alvos supervisionados DEVEM ser None, enquanto dado bruto pode permanecer para auditoria
        self.assertIsNone(samples[0].throttle)
        self.assertIsNone(samples[0].yaw)
        self.assertIsNone(samples[0].pitch)
        self.assertIsNone(samples[0].roll)
        self.assertEqual(samples[0].throttle_raw, RAW_MIN)

    def test_p2_4_clock_mapper_bracket_100ms_extrap_1h_drift_10ppm_and_jump(self) -> None:
        offset = 1_797_000_000_000_000_000
        mono0 = 100_000_000_000

        # 1) Bracket de 100 ms (mono_after - mono_before = 200 ms -> uncertainty = 100 ms)
        bad_bracket_samples = [
            ClockPairSample(mono0, mono0 + offset, mono0 + 1_000),
            ClockPairSample(mono0 + 1_000_000_000, mono0 + 1_100_000_000 + offset, mono0 + 1_200_000_000),
            ClockPairSample(mono0 + 2_000_000_000, mono0 + 2_000_000_000 + offset, mono0 + 2_000_001_000),
            ClockPairSample(mono0 + 3_000_000_000, mono0 + 3_000_000_000 + offset, mono0 + 3_000_001_000),
        ]
        m_bad = ClockMapper(bad_bracket_samples)
        self.assertFalse(m_bad.summary.reliable)
        self.assertEqual(m_bad.summary.unreliable_brackets_count, 1)
        _, unc_bad, rel_bad, reason_bad = m_bad.realtime_to_monotonic_ns_detailed(mono0 + offset + 500_000_000)
        self.assertFalse(rel_bad)
        self.assertEqual(reason_bad, "clock_bracket_uncertainty_exceeded")
        self.assertGreaterEqual(unc_bad, 100_000_000)
        # Intervalo [2s, 3s] usa apenas amostras boas (1 us) -> confiável
        _, _, rel_clean, _ = m_bad.realtime_to_monotonic_ns_detailed(mono0 + offset + 2_500_000_000)
        self.assertTrue(rel_clean)

        # 2) Extrapolação de 1 hora além da última amostra -> rejeitada!
        good_samples = [
            ClockPairSample(mono0, mono0 + offset, mono0 + 1_000),
            ClockPairSample(mono0 + 1_000_000_000, mono0 + 1_000_000_000 + offset, mono0 + 1_000_001_000),
        ]
        m_extrap = ClockMapper(good_samples)
        _, _, rel_1h, reason_1h = m_extrap.realtime_to_monotonic_ns_detailed(
            mono0 + offset + 3600 * 1_000_000_000
        )
        self.assertFalse(rel_1h)
        self.assertEqual(reason_1h, "clock_extrapolation_exceeded")

        # 3) Deriva gradual de 10 ppm durante 1 hora (36 ms acumulados, 10 us/s @ 1 Hz) -> ACEITA!
        drift_samples = []
        for sec in range(0, 3601, 10):  # a cada 10 s -> 100 us por passo (10 ppm exatos)
            m_t = mono0 + sec * 1_000_000_000
            r_t = m_t + offset + sec * 10_000  # +10 us por segundo = 10 ppm
            drift_samples.append(ClockPairSample(m_t, r_t, m_t + 1_000))
        # I4-A: amostragem de 10 s excede o teto padrão de 5 s; configurado aqui.
        m_drift = ClockMapper(drift_samples, max_interpolation_gap_ns=10_000_000_000)
        self.assertFalse(m_drift.summary.clock_jump_detected)
        self.assertTrue(m_drift.summary.reliable)
        self.assertEqual(m_drift.summary.offset_span_ns, 36_000_000)
        # Interpolação no meio (t=1805 s) deve recuperar mono exato com erro < 1 us
        target_mono = mono0 + 1805 * 1_000_000_000
        target_real = target_mono + offset + 1805 * 10_000
        est_mono, _, rel_drift, _ = m_drift.realtime_to_monotonic_ns_detailed(target_real)
        self.assertTrue(rel_drift)
        self.assertLessEqual(abs(est_mono - target_mono), 1_000)

        # 4) Salto abrupto de +10 ms mascarado por bracket ruidoso intermediário -> DETECTADO!
        masked_jump = [
            ClockPairSample(mono0, mono0 + offset, mono0 + 1_000),
            ClockPairSample(mono0 + 1_000_000_000, mono0 + 1_050_000_000 + offset, mono0 + 1_200_000_000),
            ClockPairSample(mono0 + 2_000_000_000, mono0 + 2_010_000_000 + offset, mono0 + 2_000_001_000),
        ]
        m_masked = ClockMapper(masked_jump)
        self.assertTrue(m_masked.summary.clock_jump_detected)
        self.assertFalse(m_masked.summary.reliable)

    def test_p2_5_invalid_frame_with_spurious_future_ts_does_not_advance_pointers(self) -> None:
        base = 770_000_000_000
        raw_frames = [
            RawVideoFrame(SID, 0, source_pts_raw=(base + 10_000_000) // 1000, source_clock="CLOCK_MONOTONIC", source_valid=True),
            # Frame inválido com timestamp espúrio +1000 segundos no futuro!
            RawVideoFrame(SID, 1, source_pts_raw=(base + 1_000_000_000_000) // 1000, source_clock="CLOCK_MONOTONIC", source_valid=False),
            # Frame válido normal em +26.7 ms
            RawVideoFrame(SID, 2, source_pts_raw=(base + 26_667_000) // 1000, source_clock="CLOCK_MONOTONIC", source_valid=True),
        ]
        frames = list(build_frame_records(raw_frames))
        self.assertFalse(frames[1].valid)
        self.assertTrue(frames[2].valid)
        self.assertFalse(frames[2].timestamp_regression)

        actions = [
            make_action(0, base, record_subtype="initial_snapshot", yaw_raw=100, syn_group_end=True),
            make_action(1, base + 20_000_000, record_type="event", record_subtype="axis_event", yaw_raw=200, syn_group_id=1, syn_group_end=True),
            make_action(2, base + 500_000_000_000, record_type="event", record_subtype="axis_event", yaw_raw=9999, syn_group_id=2, syn_group_end=True),
        ]
        m = SyncMetrics()
        samples = list(synchronize_stream(frames, actions, metrics=m))
        self.assertTrue(samples[0].valid)
        self.assertEqual(samples[0].yaw_raw, 100)
        self.assertFalse(samples[1].valid)
        self.assertEqual(samples[1].invalid_reason, "source_frame_invalid")
        # Frame 2 NÃO foi contaminado pelo frame 1: recebe action 1 (20ms), NUNCA action 2 (+500s)!
        self.assertTrue(samples[2].valid)
        self.assertEqual(samples[2].action_id, 1)
        self.assertEqual(samples[2].yaw_raw, 200)
        self.assertEqual(m.frame_timestamp_regressions, 0)

    def test_p3_explicit_heap_and_pending_group_limits(self) -> None:
        base = 780_000_000_000
        # 1) Excede max_reorder_heap_size=3
        actions = [make_action(i, base + i * 1_000_000, record_subtype="initial_snapshot" if i == 0 else "periodic_snapshot", syn_group_end=True) for i in range(6)]
        frames = [make_frame(0, base + 10_000_000)]
        m_heap = SyncMetrics()
        list(synchronize_stream(frames, actions, config=SyncConfig(max_reorder_heap_size=3), metrics=m_heap))
        self.assertFalse(m_heap.session_valid)
        self.assertIn("reorder_heap_capacity_exceeded", m_heap.session_rejection_reasons)

        # 2) Excede max_pending_group_size=2
        actions_pg = [
            make_action(0, base, record_subtype="initial_snapshot", syn_group_end=True),
            make_action(1, base + 1_000_000, record_type="event", record_subtype="axis_event", syn_group_id=1, syn_group_end=False),
            make_action(2, base + 1_000_000, record_type="event", record_subtype="axis_event", syn_group_id=1, syn_group_end=False),
            make_action(3, base + 1_000_000, record_type="event", record_subtype="axis_event", syn_group_id=1, syn_group_end=True),
        ]
        m_pg = SyncMetrics()
        list(synchronize_stream(frames, actions_pg, config=SyncConfig(max_pending_group_size=2), metrics=m_pg))
        self.assertFalse(m_pg.session_valid)
        self.assertIn("pending_group_capacity_exceeded", m_pg.session_rejection_reasons)


if __name__ == "__main__":
    unittest.main()
