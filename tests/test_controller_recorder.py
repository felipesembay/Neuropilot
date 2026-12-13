"""Testes unitários do módulo controller.py (Etapa 03 — I2).

Executa integralmente com mocks e dados sintéticos, sem exigir hardware físico.
"""

from __future__ import annotations

from dataclasses import dataclass
import errno
from pathlib import Path
import struct
import sys
import threading
import time
import unittest

from evdev import ecodes

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from neuropilot.recorder.config import (
    AxisCalibration,
    ControllerCalibration,
    ControllerConfig,
    ControllerIdentity,
    DEFAULT_CONTROLLER_NAME,
    DEFAULT_CONTROLLER_PRODUCT,
    DEFAULT_CONTROLLER_VENDOR,
    RAW_MAX,
    RAW_MIN,
)
from neuropilot.recorder.controller import (
    AmbiguousControllerError,
    BUS_VIRTUAL,
    ControllerError,
    ControllerNotFoundError,
    EVIOCSCLOCKID,
    PhysicalControllerRecorder,
    discover_physical_controller,
)


@dataclass
class FakeDeviceInfo:
    bustype: int
    vendor: int
    product: int
    version: int = 1


@dataclass
class FakeAbsInfo:
    value: int
    min: int = RAW_MIN
    max: int = RAW_MAX
    fuzz: int = 0
    flat: int = 0


@dataclass
class FakeInputEvent:
    sec: int
    usec: int
    type: int
    code: int
    value: int


def make_ev(ts_ns: int, ev_type: int, ev_code: int, ev_value: int) -> FakeInputEvent:
    return FakeInputEvent(
        sec=ts_ns // 1_000_000_000,
        usec=(ts_ns % 1_000_000_000) // 1_000,
        type=ev_type,
        code=ev_code,
        value=ev_value,
    )


class FakeInputDevice:
    """Simula evdev.InputDevice sem acessar /dev/input."""

    def __init__(
        self,
        path: str = "/dev/input/event99",
        name: str = DEFAULT_CONTROLLER_NAME,
        vendor: int = DEFAULT_CONTROLLER_VENDOR,
        product: int = DEFAULT_CONTROLLER_PRODUCT,
        bustype: int = 0x03,  # BUS_USB
        phys: str = "usb-0000:00:14.0-1/input0",
        uniq: str = "",
        abs_values: dict[int, int] | None = None,
        abs_codes: tuple[int, ...] = (
            ecodes.ABS_Y,
            ecodes.ABS_X,
            ecodes.ABS_RY,
            ecodes.ABS_RX,
            ecodes.ABS_Z,
        ),
        stale_events: list[FakeInputEvent] | None = None,
        batches: list[list[FakeInputEvent] | OSError] | None = None,
    ) -> None:
        self.path = path
        self.name = name
        self.phys = phys
        self.uniq = uniq
        self.info = FakeDeviceInfo(bustype=bustype, vendor=vendor, product=product)
        self.fd = 42
        self._abs_codes = abs_codes
        self._abs_values = {
            ecodes.ABS_Y: RAW_MAX,  # throttle mínimo
            ecodes.ABS_X: 120,
            ecodes.ABS_RY: -1,
            ecodes.ABS_RX: -557,
            ecodes.ABS_Z: 0,
        }
        if abs_values:
            self._abs_values.update(abs_values)
        self._stale = list(stale_events or [])
        self._batches = list(batches or [])
        self.closed = False
        self.grab_called = False

    def grab(self) -> None:
        self.grab_called = True

    def capabilities(self, verbose: bool = False, absinfo: bool = True) -> dict:
        return {
            ecodes.EV_ABS: [(c, self.absinfo(c)) for c in self._abs_codes],
            ecodes.EV_KEY: [ecodes.BTN_SOUTH, ecodes.BTN_EAST],
        }

    def absinfo(self, axis_num: int) -> FakeAbsInfo:
        return FakeAbsInfo(value=self._abs_values.get(axis_num, 0))

    def read_one(self) -> FakeInputEvent | None:
        if self._stale:
            return self._stale.pop(0)
        return None

    def read(self) -> list[FakeInputEvent]:
        if not self._batches:
            raise BlockingIOError(errno.EAGAIN, "no events")
        nxt = self._batches.pop(0)
        if isinstance(nxt, OSError):
            raise nxt
        return nxt

    def close(self) -> None:
        self.closed = True


class FakeClock:
    def __init__(self, start_ns: int = 1_000_000_000_000) -> None:
        self.now_ns = start_ns

    def __call__(self) -> int:
        return self.now_ns

    def advance_ns(self, delta_ns: int) -> int:
        self.now_ns += delta_ns
        return self.now_ns


class TestDiscovery(unittest.TestCase):
    def test_identifies_valid_physical_thrustmaster(self) -> None:
        devices = {
            "/dev/input/event1": FakeInputDevice(
                path="/dev/input/event1", name="AT Translated Set 2 keyboard",
                vendor=0x0001, product=0x0001, abs_codes=(),
            ),
            "/dev/input/event9": FakeInputDevice(path="/dev/input/event9"),
        }
        found = discover_physical_controller(
            device_paths_fn=lambda: devices.keys(),
            open_device_fn=lambda p: devices[p],
        )
        self.assertEqual(found.path, "/dev/input/event9")
        self.assertEqual(found.vendor, DEFAULT_CONTROLLER_VENDOR)
        self.assertEqual(found.product, DEFAULT_CONTROLLER_PRODUCT)
        self.assertEqual(found.abs_limits["throttle"]["value"], RAW_MAX)
        self.assertTrue(devices["/dev/input/event9"].closed)
        self.assertFalse(devices["/dev/input/event9"].grab_called)

    def test_rejects_virtual_and_incompatible_devices(self) -> None:
        devices = {
            "/dev/input/event10": FakeInputDevice(
                path="/dev/input/event10", name="NeuroPilot FPV",
                vendor=0x0001, product=0x0001, bustype=0x03,
            ),
            "/dev/input/event11": FakeInputDevice(
                path="/dev/input/event11", name="Microsoft X-Box 360 pad 0",
                vendor=0x28DE, product=0x11FF, bustype=0x03,
            ),
            "/dev/input/event12": FakeInputDevice(
                path="/dev/input/event12", name=DEFAULT_CONTROLLER_NAME,
                vendor=DEFAULT_CONTROLLER_VENDOR, product=DEFAULT_CONTROLLER_PRODUCT,
                bustype=BUS_VIRTUAL,
            ),
            "/dev/input/event13": FakeInputDevice(
                path="/dev/input/event13", name=DEFAULT_CONTROLLER_NAME,
                vendor=0x1111, product=0x2222,
            ),
            "/dev/input/event14": FakeInputDevice(
                path="/dev/input/event14", name=DEFAULT_CONTROLLER_NAME,
                abs_codes=(ecodes.ABS_X, ecodes.ABS_Y),  # faltam RX e RY
            ),
        }
        with self.assertRaises(ControllerNotFoundError):
            discover_physical_controller(
                device_paths_fn=lambda: devices.keys(),
                open_device_fn=lambda p: devices[p],
            )

    def test_rejects_ambiguous_matches(self) -> None:
        devices = {
            "/dev/input/event9": FakeInputDevice(path="/dev/input/event9"),
            "/dev/input/event15": FakeInputDevice(path="/dev/input/event15"),
        }
        with self.assertRaises(AmbiguousControllerError):
            discover_physical_controller(
                device_paths_fn=lambda: devices.keys(),
                open_device_fn=lambda p: devices[p],
            )


class TestNormalization(unittest.TestCase):
    def test_normalization_limits_and_non_zero_centers(self) -> None:
        cal = ControllerCalibration()
        # Throttle: 32767 -> 0.0, -32768 -> 1.0
        self.assertAlmostEqual(cal.throttle.normalize(RAW_MAX), 0.0, places=6)
        self.assertAlmostEqual(cal.throttle.normalize(RAW_MIN), 1.0, places=6)
        self.assertAlmostEqual(cal.throttle.normalize(0), 32767 / 65535, places=5)
        # Saturação sem erro
        self.assertEqual(cal.throttle.normalize(40000), 0.0)
        self.assertEqual(cal.throttle.normalize(-40000), 1.0)

        # Yaw (centro=120, não invertido)
        self.assertEqual(cal.yaw.normalize(120), 0.0)
        self.assertNotEqual(cal.yaw.normalize(0), 0.0)
        self.assertAlmostEqual(cal.yaw.normalize(RAW_MIN), -1.0, places=6)
        self.assertAlmostEqual(cal.yaw.normalize(RAW_MAX), 1.0, places=6)

        # Pitch (centro=-1, invertido: -32768 frente/nariz baixo -> +1.0)
        self.assertEqual(cal.pitch.normalize(-1), 0.0)
        self.assertAlmostEqual(cal.pitch.normalize(RAW_MIN), 1.0, places=6)
        self.assertAlmostEqual(cal.pitch.normalize(RAW_MAX), -1.0, places=6)

        # Roll (centro=-557, não invertido)
        self.assertEqual(cal.roll.normalize(-557), 0.0)
        self.assertNotEqual(cal.roll.normalize(0), 0.0)
        self.assertAlmostEqual(cal.roll.normalize(RAW_MIN), -1.0, places=6)
        self.assertAlmostEqual(cal.roll.normalize(RAW_MAX), 1.0, places=6)

    def test_rejects_destructive_deadzone(self) -> None:
        with self.assertRaises(ValueError):
            AxisCalibration(axis_name="yaw", ecode=ecodes.ABS_X, deadzone=0.05)


class TestControllerRecorderBehavior(unittest.TestCase):
    def _make_recorder(
        self,
        device: FakeInputDevice,
        clock: FakeClock,
        *,
        queue_maxsize: int = 1024,
        snapshot_hz: int = 120,
        on_disconnect=None,
    ) -> tuple[PhysicalControllerRecorder, list[tuple[int, int, bytes]]]:
        ioctl_calls: list[tuple[int, int, bytes]] = []

        def fake_ioctl(fd: int, req: int, arg: bytes):
            ioctl_calls.append((fd, req, arg))
            return 0

        cfg = ControllerConfig(
            session_id="test_session",
            snapshot_hz=snapshot_hz,
            queue_maxsize=queue_maxsize,
        )
        rec = PhysicalControllerRecorder(
            cfg,
            device_paths_fn=lambda: [device.path],
            open_device_fn=lambda _p: device,
            ioctl_fn=fake_ioctl,
            clock_ns_fn=clock,
            use_selector=False,
            on_disconnect=on_disconnect,
        )
        return rec, ioctl_calls

    def test_open_configures_clock_drains_stale_and_emits_initial_snapshot(self) -> None:
        clock = FakeClock(5_000_000_000)
        stale = [make_ev(1_000_000, ecodes.EV_ABS, ecodes.ABS_X, 9999)]
        dev = FakeInputDevice(stale_events=stale)
        rec, ioctls = self._make_recorder(dev, clock)

        discovered = rec.open()
        self.assertEqual(discovered.path, dev.path)
        self.assertFalse(dev.grab_called)
        self.assertEqual(len(ioctls), 1)
        self.assertEqual(ioctls[0][1], EVIOCSCLOCKID)
        self.assertEqual(struct.unpack("i", ioctls[0][2])[0], time.CLOCK_MONOTONIC)
        self.assertIsNone(dev.read_one())  # fila pré-existente drenada

        records = rec.drain_queue()
        self.assertEqual(len(records), 1)
        init = records[0]
        self.assertEqual(init.record_type, "snapshot")
        self.assertEqual(init.record_subtype, "initial_snapshot")
        self.assertEqual(init.timestamp_ns, 5_000_000_000)
        self.assertEqual(init.snapshot_timestamp_ns, 5_000_000_000)
        self.assertIsNone(init.kernel_timestamp_ns)
        self.assertEqual(init.throttle_raw, RAW_MAX)
        self.assertEqual(init.throttle, 0.0)
        self.assertEqual(init.yaw_raw, 120)
        self.assertEqual(init.yaw, 0.0)
        self.assertEqual(init.pitch_raw, -1)
        self.assertEqual(init.roll_raw, -557)
        self.assertTrue(init.state_valid)
        rec.close()

    def test_syn_report_atomic_multi_axis_and_same_timestamp_ordering(self) -> None:
        clock = FakeClock(10_000_000_000)
        dev = FakeInputDevice()
        rec, _ = self._make_recorder(dev, clock)
        rec.open()
        rec.drain_queue()  # descarta initial_snapshot

        t_ev = 10_005_000_000
        t_rx = 10_005_250_000

        # Envia 3 eventos no mesmo timestamp antes do SYN_REPORT
        rec.process_input_event(make_ev(t_ev, ecodes.EV_ABS, ecodes.ABS_Y, -32768), received_ns=t_rx)
        rec.process_input_event(make_ev(t_ev, ecodes.EV_ABS, ecodes.ABS_X, 32767), received_ns=t_rx)
        rec.process_input_event(make_ev(t_ev, ecodes.EV_KEY, ecodes.BTN_SOUTH, 1), received_ns=t_rx)

        # Antes do SYN_REPORT, estado compartilhado NÃO deve expor atualização parcial!
        raw_before, _, valid_before = rec.current_state_snapshot()
        self.assertTrue(valid_before)
        self.assertEqual(raw_before["throttle"], RAW_MAX)
        self.assertEqual(raw_before["yaw"], 120)
        self.assertEqual(len(rec.drain_queue()), 0)

        # SYN_REPORT comita atomicamente os dois eixos e preserva a ordem dos 3 eventos
        rec.process_input_event(make_ev(t_ev, ecodes.EV_SYN, ecodes.SYN_REPORT, 0), received_ns=t_rx)
        records = rec.drain_queue()
        self.assertEqual(len(records), 3)
        self.assertEqual([r.event_code for r in records], [ecodes.ABS_Y, ecodes.ABS_X, ecodes.BTN_SOUTH])
        self.assertEqual([r.action_id for r in records], [1, 2, 3])
        self.assertEqual([r.record_subtype for r in records], ["axis_event", "axis_event", "other_event"])
        for r in records:
            self.assertEqual(r.record_type, "event")
            self.assertEqual(r.timestamp_ns, t_ev)
            self.assertEqual(r.kernel_timestamp_ns, t_ev)
            self.assertEqual(r.received_ns, t_rx)
            self.assertIsNone(r.snapshot_timestamp_ns)
            self.assertEqual(r.throttle_raw, -32768)
            self.assertEqual(r.throttle, 1.0)
            self.assertEqual(r.yaw_raw, 32767)
            self.assertEqual(r.yaw, 1.0)
            self.assertEqual(r.throttle_updated_ns, t_ev)
            self.assertEqual(r.yaw_updated_ns, t_ev)
            # Pitch e roll não mudaram: preservam timestamp inicial
            self.assertEqual(r.pitch_updated_ns, 10_000_000_000)
            self.assertEqual(r.roll_updated_ns, 10_000_000_000)
        rec.close()

    def test_state_persists_across_snapshots_without_new_events(self) -> None:
        clock = FakeClock(20_000_000_000)
        dev = FakeInputDevice()
        rec, _ = self._make_recorder(dev, clock)
        rec.open()
        rec.drain_queue()

        # Move throttle para 50% e pitch para frente (+1.0)
        t_ev = 20_004_000_000
        rec.process_input_event(make_ev(t_ev, ecodes.EV_ABS, ecodes.ABS_Y, 0), received_ns=t_ev + 100_000)
        rec.process_input_event(make_ev(t_ev, ecodes.EV_ABS, ecodes.ABS_RY, RAW_MIN), received_ns=t_ev + 100_000)
        rec.process_input_event(make_ev(t_ev, ecodes.EV_SYN, ecodes.SYN_REPORT, 0), received_ns=t_ev + 100_000)
        rec.drain_queue()

        # Sem novos eventos, emite 3 snapshots periódicos a 120 Hz
        base_ns = 20_000_000_000
        slot = 1
        for step in (1, 2, 3):
            now_ns = base_ns + (step * 1_000_000_000) // 120 + 50_000
            slot = rec.step_snapshot_schedule(base_ns=base_ns, slot_index=slot, now_ns=now_ns)

        snaps = rec.drain_queue()
        self.assertEqual(len(snaps), 3)
        for s in snaps:
            self.assertEqual(s.record_type, "snapshot")
            self.assertEqual(s.record_subtype, "periodic_snapshot")
            self.assertEqual(s.throttle_raw, 0)
            self.assertEqual(s.pitch_raw, RAW_MIN)
            self.assertAlmostEqual(s.pitch, 1.0, places=6)
            self.assertEqual(s.throttle_updated_ns, t_ev)
            self.assertEqual(s.pitch_updated_ns, t_ev)
            self.assertEqual(s.timestamp_ns, s.snapshot_timestamp_ns)
            self.assertIsNone(s.kernel_timestamp_ns)
        rec.close()

    def test_periodic_schedule_missed_deadlines_no_retroactive_snapshots(self) -> None:
        clock = FakeClock(30_000_000_000)
        dev = FakeInputDevice()
        rec, _ = self._make_recorder(dev, clock, snapshot_hz=120)
        rec.open()
        rec.drain_queue()

        base_ns = 30_000_000_000
        # Slot 1 no tempo esperado (+0.1 ms)
        slot = rec.step_snapshot_schedule(
            base_ns=base_ns,
            slot_index=1,
            now_ns=base_ns + (1 * 1_000_000_000) // 120 + 100_000,
        )
        self.assertEqual(slot, 2)

        # Atraso grande: acorda apenas no slot 6 (slots 2, 3, 4, 5 perdidos = 4 deadlines perdidos)
        late_now = base_ns + (6 * 1_000_000_000) // 120 + 200_000
        slot = rec.step_snapshot_schedule(base_ns=base_ns, slot_index=slot, now_ns=late_now)
        self.assertEqual(slot, 7)

        snaps = rec.drain_queue()
        # Apenas 2 snapshots emitidos (nenhum retroativo para os 4 slots perdidos!)
        self.assertEqual(len(snaps), 2)
        self.assertEqual(snaps[1].timestamp_ns, late_now)
        self.assertGreater(snaps[1].timestamp_ns, snaps[0].timestamp_ns)

        st = rec.stats()
        self.assertEqual(st["missed_deadlines_count"], 4)
        self.assertEqual(st["periodic_snapshots_count"], 2)
        rec.close()

    def test_syn_dropped_invalidates_state_and_resyncs(self) -> None:
        clock = FakeClock(40_000_000_000)
        dev = FakeInputDevice()
        rec, _ = self._make_recorder(dev, clock)
        rec.open()
        rec.drain_queue()

        # Evento parcial pendente antes do SYN_DROPPED deve ser descartado
        rec.process_input_event(make_ev(40_001_000_000, ecodes.EV_ABS, ecodes.ABS_X, 20000), received_ns=40_001_100_000)
        # Chega SYN_DROPPED
        rec.process_input_event(make_ev(40_002_000_000, ecodes.EV_SYN, ecodes.SYN_DROPPED, 0), received_ns=40_002_100_000)

        # Estado DEVE estar inválido imediatamente
        _, _, valid_during = rec.current_state_snapshot()
        self.assertFalse(valid_during)

        # Snapshot emitido durante a janela de drop carrega state_valid=False
        clock.now_ns = 40_008_400_000
        rec.step_snapshot_schedule(base_ns=40_000_000_000, slot_index=1, now_ns=clock.now_ns)

        # Evento intermediário antes do SYN_REPORT delimitador deve ser ignorado
        rec.process_input_event(make_ev(40_009_000_000, ecodes.EV_ABS, ecodes.ABS_X, 9999), received_ns=40_009_100_000)
        _, _, valid_still = rec.current_state_snapshot()
        self.assertFalse(valid_still)

        # Estado real atualizado no driver do kernel para absinfo()
        dev._abs_values[ecodes.ABS_X] = -12345
        dev._abs_values[ecodes.ABS_Y] = 1000
        clock.now_ns = 40_010_000_000

        # SYN_REPORT fecha o SYN_DROPPED e dispara ressincronização via absinfo()
        rec.process_input_event(make_ev(40_010_000_000, ecodes.EV_SYN, ecodes.SYN_REPORT, 0), received_ns=40_010_100_000)
        raw_after, updated_after, valid_after = rec.current_state_snapshot()
        self.assertTrue(valid_after)
        self.assertEqual(raw_after["yaw"], -12345)
        self.assertEqual(raw_after["throttle"], 1000)
        self.assertEqual(updated_after["yaw"], 40_010_000_000)

        records = rec.drain_queue()
        self.assertEqual([r.record_subtype for r in records], ["syn_dropped", "periodic_snapshot", "resync_snapshot"])
        self.assertFalse(records[0].state_valid)
        self.assertFalse(records[1].state_valid)
        self.assertTrue(records[2].state_valid)
        self.assertEqual(records[2].yaw_raw, -12345)

        st = rec.stats()
        self.assertEqual(st["syn_dropped_count"], 1)
        self.assertEqual(st["resync_snapshots_count"], 1)
        rec.close()

    def test_syn_dropped_waits_for_next_syn_report_across_reads(self) -> None:
        clock = FakeClock(45_000_000_000)
        dev = FakeInputDevice(
            batches=[
                # Lote 1: SYN_DROPPED sem SYN_REPORT ainda
                [make_ev(45_001_000_000, ecodes.EV_SYN, ecodes.SYN_DROPPED, 0)],
                # Lote 2: evento parcial descartável antes do próximo SYN_REPORT
                [make_ev(45_002_000_000, ecodes.EV_ABS, ecodes.ABS_RX, 9999)],
                # Lote 3: próximo SYN_REPORT fecha o drop e dispara ressincronização via absinfo
                [make_ev(45_003_000_000, ecodes.EV_SYN, ecodes.SYN_REPORT, 0)],
            ]
        )
        rec, _ = self._make_recorder(dev, clock)
        rec.open()
        rec.drain_queue()
        dev._abs_values[ecodes.ABS_RX] = 4321

        # Após lote 1: estado permanece inválido aguardando SYN_REPORT
        clock.advance_ns(1_000_000)
        rec._read_available_events()
        _, _, valid1 = rec.current_state_snapshot()
        self.assertFalse(valid1)

        # Após lote 2: evento parcial antes de SYN_REPORT é ignorado; estado segue inválido
        clock.advance_ns(1_000_000)
        rec._read_available_events()
        raw2, _, valid2 = rec.current_state_snapshot()
        self.assertFalse(valid2)
        self.assertNotEqual(raw2["roll"], 9999)

        # Após lote 3 (SYN_REPORT): ressincroniza via absinfo() e restaura state_valid=True
        clock.advance_ns(1_000_000)
        rec._read_available_events()
        raw3, _, valid3 = rec.current_state_snapshot()
        self.assertTrue(valid3)
        self.assertEqual(raw3["roll"], 4321)
        recs = rec.drain_queue()
        self.assertEqual([r.record_subtype for r in recs], ["syn_dropped", "resync_snapshot"])
        self.assertFalse(recs[0].state_valid)
        self.assertTrue(recs[1].state_valid)
        rec.close()

    def test_kernel_timestamp_regression_is_counted(self) -> None:
        clock = FakeClock(48_000_000_000)
        dev = FakeInputDevice()
        rec, _ = self._make_recorder(dev, clock)
        rec.open()
        rec.drain_queue()

        rec.process_input_event(make_ev(48_010_000_000, ecodes.EV_ABS, ecodes.ABS_X, 100), received_ns=48_010_100_000)
        rec.process_input_event(make_ev(48_010_000_000, ecodes.EV_SYN, ecodes.SYN_REPORT, 0), received_ns=48_010_100_000)
        rec.process_input_event(make_ev(48_005_000_000, ecodes.EV_ABS, ecodes.ABS_X, 200), received_ns=48_011_100_000)
        rec.process_input_event(make_ev(48_005_000_000, ecodes.EV_SYN, ecodes.SYN_REPORT, 0), received_ns=48_011_100_000)

        self.assertEqual(rec.stats()["kernel_ts_regressions"], 1)
        rec.close()

    def test_queue_overflow_is_tracked_never_silent(self) -> None:
        clock = FakeClock(50_000_000_000)
        dev = FakeInputDevice()
        # Fila comporta apenas 2 registros (1 será o initial_snapshot)
        rec, _ = self._make_recorder(dev, clock, queue_maxsize=2)
        rec.open()

        t = 50_001_000_000
        # 3 eventos no mesmo grupo SYN_REPORT -> 1 entra na fila, 2 sofrem overflow
        rec.process_input_event(make_ev(t, ecodes.EV_ABS, ecodes.ABS_X, 500), received_ns=t + 10_000)
        rec.process_input_event(make_ev(t, ecodes.EV_ABS, ecodes.ABS_Y, 500), received_ns=t + 10_000)
        rec.process_input_event(make_ev(t, ecodes.EV_ABS, ecodes.ABS_RX, 500), received_ns=t + 10_000)
        rec.process_input_event(make_ev(t, ecodes.EV_SYN, ecodes.SYN_REPORT, 0), received_ns=t + 10_000)

        # 1 snapshot adicional também sofre overflow
        rec.step_snapshot_schedule(base_ns=50_000_000_000, slot_index=1, now_ns=50_009_000_000)

        st = rec.stats()
        self.assertEqual(st["queue_overflow_count"], 3)
        self.assertEqual(st["dropped_events_count"], 2)
        self.assertEqual(st["dropped_snapshots_count"], 1)
        self.assertEqual(len(rec.drain_queue()), 2)
        rec.close()

    def test_disconnect_detection_and_safe_shutdown(self) -> None:
        disconnect_reasons: list[str] = []
        disconnected_ev = threading.Event()

        def on_disc(reason: str) -> None:
            disconnect_reasons.append(reason)
            disconnected_ev.set()

        dev = FakeInputDevice(
            batches=[
                [
                    make_ev(60_001_000_000, ecodes.EV_ABS, ecodes.ABS_X, 1000),
                    make_ev(60_001_000_000, ecodes.EV_SYN, ecodes.SYN_REPORT, 0),
                ],
                OSError(errno.ENODEV, "No such device"),
            ]
        )
        # Usa relógio real monotônico para a thread de snapshots rodar normalmente
        rec, _ = self._make_recorder(dev, time.monotonic_ns, on_disconnect=on_disc)
        rec.start()
        self.assertTrue(disconnected_ev.wait(timeout=2.0))
        rec.close()

        st = rec.stats()
        self.assertTrue(st["disconnected"])
        self.assertFalse(st["state_valid"])
        self.assertIsNotNone(st["disconnect_ns"])
        self.assertEqual(len(disconnect_reasons), 1)
        self.assertTrue(dev.closed)
        # close() idempotente e impede restart
        rec.close()
        with self.assertRaises(ControllerError):
            rec.start()

    def test_context_manager_live_snapshots_and_clean_release(self) -> None:
        dev = FakeInputDevice()
        rec, _ = self._make_recorder(dev, time.monotonic_ns, snapshot_hz=120)
        with rec:
            time.sleep(0.12)
        self.assertTrue(dev.closed)
        records = rec.drain_queue()
        periodic = [r for r in records if r.record_subtype == "periodic_snapshot"]
        self.assertGreaterEqual(len(periodic), 8)
        # Timestamps estritamente crescentes
        ts_list = [r.timestamp_ns for r in periodic]
        self.assertEqual(ts_list, sorted(ts_list))
        self.assertTrue(all(b > a for a, b in zip(ts_list, ts_list[1:])))
        st = rec.stats()
        self.assertFalse(st["disconnected"])
        self.assertEqual(st["queue_overflow_count"], 0)
        self.assertEqual(st["kernel_ts_regressions"], 0)

    def test_p0_1_snapshot_atomic_timestamp_and_state_race(self) -> None:
        """Reproduz deterministicamente a corrida snapshot vs evento (P0-1)."""
        clock = FakeClock(70_000_000_000)
        dev = FakeInputDevice()
        rec, _ = self._make_recorder(dev, clock)
        rec.open()
        rec.drain_queue()

        # Simula evento sendo comitado exatamente quando a thread de snapshot tenta adquirir o lock
        entered_lock = threading.Event()
        release_event_commit = threading.Event()
        orig_lock = rec._state_lock

        class InstrumentedLock:
            def __init__(self, inner):
                self._inner = inner
                self.first_commit_held = False

            def __enter__(self):
                self._inner.acquire()
                return self

            def __exit__(self, *args):
                self._inner.release()

        rec._state_lock = InstrumentedLock(orig_lock)
        # Thread 1 segura _state_lock simulando commit em t = +10ms
        orig_lock.acquire()
        rec._raw_axes["throttle"] = RAW_MIN
        clock.advance_ns(10_000_000)
        rec._axis_updated_ns["throttle"] = clock.now_ns  # 70_010_000_000
        rec._syn_group_id = 1

        def run_snapshot():
            entered_lock.set()
            # Chama step_snapshot_schedule com now_ns=None (como _snapshot_loop)
            rec.step_snapshot_schedule(base_ns=70_000_000_000, slot_index=1, now_ns=None)

        t = threading.Thread(target=run_snapshot)
        t.start()
        entered_lock.wait(timeout=1.0)
        time.sleep(0.01)
        # Avança o relógio 1 ms antes de liberar o lock (snapshot só lê clock DENTRO do lock!)
        clock.advance_ns(1_000_000)  # 70_011_000_000
        orig_lock.release()
        t.join(timeout=2.0)

        snaps = rec.drain_queue()
        self.assertEqual(len(snaps), 1)
        snap = snaps[0]
        # Invariante P0-1: timestamp do snapshot >= max(axis_updated_ns)
        self.assertEqual(snap.throttle_raw, RAW_MIN)
        self.assertGreaterEqual(snap.snapshot_timestamp_ns, snap.throttle_updated_ns)
        self.assertEqual(snap.snapshot_timestamp_ns, 70_011_000_000)
        self.assertEqual(snap.syn_group_id, 1)
        rec.close()

    def test_p0_1_absinfo_query_uses_post_query_timestamp_and_span(self) -> None:
        clock = FakeClock(80_000_000_000)
        dev = FakeInputDevice()
        orig_absinfo = dev.absinfo

        def slow_absinfo(axis_num: int):
            clock.advance_ns(500_000)  # 0.5 ms por eixo = 2.0 ms total para 4 eixos
            return orig_absinfo(axis_num)

        dev.absinfo = slow_absinfo  # type: ignore[method-assign]
        rec, _ = self._make_recorder(dev, clock)
        rec.open()
        init = rec.drain_queue()[0]
        # Timestamp atribuído é pós-leitura (nunca anterior ao estado observado)
        self.assertEqual(init.acquisition_span_ns, 2_000_000)
        self.assertEqual(init.snapshot_timestamp_ns, init.throttle_updated_ns)
        self.assertEqual(init.snapshot_timestamp_ns, clock.now_ns)
        rec.close()

    def test_p1_1_syn_report_sets_explicit_group_end_delimiter(self) -> None:
        clock = FakeClock(90_000_000_000)
        dev = FakeInputDevice()
        rec, _ = self._make_recorder(dev, clock)
        rec.open()
        rec.drain_queue()

        t1 = 90_001_000_000
        t2 = 90_001_200_000
        rec.process_input_event(make_ev(t1, ecodes.EV_ABS, ecodes.ABS_Y, 0), received_ns=t2 + 50_000)
        rec.process_input_event(make_ev(t2, ecodes.EV_ABS, ecodes.ABS_X, 5000), received_ns=t2 + 50_000)
        rec.process_input_event(make_ev(t2, ecodes.EV_SYN, ecodes.SYN_REPORT, 0), received_ns=t2 + 50_000)

        recs = rec.drain_queue()
        self.assertEqual(len(recs), 2)
        self.assertFalse(recs[0].syn_group_end)
        self.assertTrue(recs[1].syn_group_end)
        self.assertEqual(recs[0].syn_report_timestamp_ns, t2)
        self.assertEqual(recs[1].syn_report_timestamp_ns, t2)
        rec.close()

    def test_p2_1_overflow_marker_guaranteed_in_drain_records(self) -> None:
        clock = FakeClock(95_000_000_000)
        dev = FakeInputDevice()
        rec, _ = self._make_recorder(dev, clock, queue_maxsize=2)
        rec.open()

        t = 95_001_000_000
        rec.process_input_event(make_ev(t, ecodes.EV_ABS, ecodes.ABS_X, 1000), received_ns=t + 10_000)
        rec.process_input_event(make_ev(t, ecodes.EV_ABS, ecodes.ABS_Y, 1000), received_ns=t + 10_000)
        rec.process_input_event(make_ev(t, ecodes.EV_ABS, ecodes.ABS_RX, 1000), received_ns=t + 10_000)
        rec.process_input_event(make_ev(t, ecodes.EV_SYN, ecodes.SYN_REPORT, 0), received_ns=t + 10_000)

        # Mesmo com a fila permanentemente saturada, drain_records() entrega o marcador queue_overflow
        all_recs = rec.drain_records()
        ov_recs = [r for r in all_recs if r.record_subtype == "queue_overflow"]
        self.assertEqual(len(ov_recs), 1)
        self.assertFalse(ov_recs[0].state_valid)
        self.assertEqual(ov_recs[0].invalid_reason, "queue_overflow")
        self.assertEqual(ov_recs[0].event_value, 2)
        rec.close()

    def test_p2_2_disconnect_emits_explicit_critical_record_even_if_queue_full(self) -> None:
        clock = FakeClock(98_000_000_000)
        dev = FakeInputDevice(batches=[OSError(errno.ENODEV, "No such device")])
        # Fila já fica cheia com o initial_snapshot (maxsize=1)
        rec, _ = self._make_recorder(dev, clock, queue_maxsize=1)
        rec.open()
        clock.advance_ns(5_000_000)
        rec._read_available_events()

        all_recs = rec.drain_records()
        disc = [r for r in all_recs if r.record_subtype == "disconnect"]
        self.assertEqual(len(disc), 1)
        self.assertFalse(disc[0].state_valid)
        self.assertEqual(disc[0].invalid_reason, "controller_disconnected")
        self.assertEqual(disc[0].timestamp_ns, 98_005_000_000)
        rec.close()


if __name__ == "__main__":
    unittest.main()
