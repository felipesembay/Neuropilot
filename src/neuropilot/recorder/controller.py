"""Captura não exclusiva do controle físico ThrustMaster via evdev (Etapa 03 — I2)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import errno
import fcntl
import logging
import math
import os
import queue
import selectors
import statistics
import struct
import threading
import time
from typing import Callable, Iterable, Protocol

from evdev import InputDevice, ecodes, list_devices

from neuropilot.recorder.config import (
    ControllerConfig,
    ControllerIdentity,
    FLIGHT_AXES,
)
from neuropilot.recorder.integrity import IntegrityLedger
from neuropilot.recorder.stats import NsHistogram

# Linux x86_64 <linux/input.h>: _IOW('E', 0xa0, int)
EVIOCSCLOCKID = 0x400445A0
BUS_VIRTUAL = 0x06

ECODE_TO_AXIS: dict[int, str] = {code: name for name, code in FLIGHT_AXES.items()}

logger = logging.getLogger(__name__)


class ControllerError(RuntimeError):
    """Erro base na captura do controle físico."""


class ControllerNotFoundError(ControllerError):
    """Nenhum controle físico compatível encontrado."""


class AmbiguousControllerError(ControllerError):
    """Mais de um controle físico compatível encontrado."""


class ControllerShutdownError(ControllerError):
    """Encerramento solicitado, mas não confirmado: há produtores ainda ativos."""


class InputDeviceLike(Protocol):
    """Interface mínima compatível com evdev.InputDevice (facilita testes com mocks)."""

    path: str
    name: str
    phys: str
    uniq: str
    info: object
    fd: int

    def capabilities(self, verbose: bool = False, absinfo: bool = True) -> dict: ...
    def absinfo(self, axis_num: int) -> object: ...
    def read_one(self) -> object | None: ...
    def read(self) -> Iterable[object]: ...
    def close(self) -> None: ...


@dataclass(frozen=True)
class DiscoveredController:
    """Metadados de um controle físico validado."""

    path: str
    name: str
    vendor: int
    product: int
    version: int
    bustype: int
    phys: str
    uniq: str
    abs_limits: dict[str, dict[str, int]]

    def to_metadata_dict(self) -> dict:
        return {
            "path": self.path,
            "name": self.name,
            "vendor": f"0x{self.vendor:04x}",
            "product": f"0x{self.product:04x}",
            "version": self.version,
            "bustype": self.bustype,
            "phys": self.phys,
            "uniq": self.uniq,
            "abs_limits": self.abs_limits,
            "exclusive_grab": False,
            "clock_id": "CLOCK_MONOTONIC",
        }


@dataclass(frozen=True)
class ActionRecord:
    """Registro de evento nativo ou snapshot compatível com DATASET.md."""

    session_id: str
    action_id: int
    timestamp_ns: int
    record_type: str  # "event" ou "snapshot" (contrato DATASET.md)
    record_subtype: str  # "initial_snapshot", "periodic_snapshot", "resync_snapshot", "axis_event", "other_event", "syn_dropped", "queue_overflow", "disconnect"
    event_type: int | None
    event_code: int | None
    event_value: int | None
    throttle_raw: int | None
    yaw_raw: int | None
    pitch_raw: int | None
    roll_raw: int | None
    throttle: float | None
    yaw: float | None
    pitch: float | None
    roll: float | None
    kernel_timestamp_ns: int | None
    received_ns: int
    snapshot_timestamp_ns: int | None
    throttle_updated_ns: int | None
    yaw_updated_ns: int | None
    pitch_updated_ns: int | None
    roll_updated_ns: int | None
    state_valid: bool
    syn_group_id: int
    invalid_reason: str | None = None
    syn_group_end: bool | None = None
    syn_report_timestamp_ns: int | None = None
    acquisition_span_ns: int = 0

    def __post_init__(self) -> None:
        # Campos de eixo só podem ser nulos quando o estado nunca foi observado.
        if self.state_valid and any(
            getattr(self, f"{axis}{suffix}") is None
            for axis in FLIGHT_AXES
            for suffix in ("", "_raw", "_updated_ns")
        ):
            raise ValueError("Registro com state_valid=True exige estado completo dos quatro eixos.")


def _quantile(sorted_vals: list[float], q: float) -> float | None:
    if not sorted_vals:
        return None
    idx = (len(sorted_vals) - 1) * q
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (idx - lo)


MAX_INCOMPLETE_EVENTS = 32

def summarize_ns_as_ms(values_ns: list[int]) -> dict:
    """Resumo estatístico em milissegundos para listas de durações em nanossegundos."""
    if not values_ns:
        return {"count": 0}
    s = sorted(v / 1e6 for v in values_ns)
    return {
        "count": len(s),
        "min_ms": round(s[0], 3),
        "p50_ms": round(_quantile(s, 0.50), 3),
        "mean_ms": round(statistics.fmean(s), 3),
        "p95_ms": round(_quantile(s, 0.95), 3),
        "p99_ms": round(_quantile(s, 0.99), 3),
        "max_ms": round(s[-1], 3),
    }


def _extract_abs_codes(capabilities: dict) -> set[int]:
    raw_abs = capabilities.get(ecodes.EV_ABS, [])
    codes: set[int] = set()
    for item in raw_abs:
        if isinstance(item, tuple):
            codes.add(int(item[0]))
        else:
            codes.add(int(item))
    return codes


def is_matching_physical_controller(
    device: InputDeviceLike, identity: ControllerIdentity
) -> tuple[bool, str]:
    """Verifica se o dispositivo corresponde ao controle físico esperado."""
    name = (device.name or "").strip()
    name_cf = name.casefold()
    info = device.info
    vendor = int(getattr(info, "vendor", -1))
    product = int(getattr(info, "product", -1))
    bustype = int(getattr(info, "bustype", -1))

    if bustype == BUS_VIRTUAL:
        return False, "dispositivo com bustype BUS_VIRTUAL"
    if (vendor, product) in identity.rejected_vendor_products:
        return False, f"vendor:product rejeitado ({vendor:04x}:{product:04x})"
    for forbidden in identity.rejected_name_substrings:
        if forbidden.casefold() in name_cf:
            return False, f"nome contém marcador de dispositivo virtual ({forbidden!r})"
    if name_cf != identity.name.casefold():
        return False, f"nome incompatível ({name!r})"
    if vendor != identity.vendor or product != identity.product:
        return False, f"vendor:product incompatível ({vendor:04x}:{product:04x})"

    abs_codes = _extract_abs_codes(device.capabilities())
    missing = [code for code in identity.required_abs_codes if code not in abs_codes]
    if missing:
        missing_names = [ecodes.ABS.get(c, str(c)) for c in missing]
        return False, f"eixos obrigatórios ausentes: {missing_names}"

    return True, "ok"


def _build_discovered(device: InputDeviceLike) -> DiscoveredController:
    info = device.info
    abs_limits: dict[str, dict[str, int]] = {}
    for axis_name, code in FLIGHT_AXES.items():
        ai = device.absinfo(code)
        abs_limits[axis_name] = {
            "ecode": code,
            "min": int(ai.min),
            "max": int(ai.max),
            "value": int(ai.value),
            "fuzz": int(getattr(ai, "fuzz", 0)),
            "flat": int(getattr(ai, "flat", 0)),
        }
    return DiscoveredController(
        path=str(device.path),
        name=str(device.name),
        vendor=int(info.vendor),
        product=int(info.product),
        version=int(getattr(info, "version", 0)),
        bustype=int(getattr(info, "bustype", 0)),
        phys=str(getattr(device, "phys", "") or ""),
        uniq=str(getattr(device, "uniq", "") or ""),
        abs_limits=abs_limits,
    )


def discover_physical_controller(
    identity: ControllerIdentity | None = None,
    *,
    device_paths_fn: Callable[[], Iterable[str]] = list_devices,
    open_device_fn: Callable[[str], InputDeviceLike] = InputDevice,
) -> DiscoveredController:
    """Identifica dinamicamente o controle físico ThrustMaster sem fixar /dev/input/eventX."""
    ident = identity or ControllerIdentity()
    matches: list[DiscoveredController] = []
    rejected: list[str] = []

    for path in sorted(device_paths_fn()):
        device: InputDeviceLike | None = None
        try:
            device = open_device_fn(path)
            ok, reason = is_matching_physical_controller(device, ident)
            if ok:
                matches.append(_build_discovered(device))
            else:
                rejected.append(f"{path} ({getattr(device, 'name', '?')}): {reason}")
        except OSError as exc:
            rejected.append(f"{path}: erro ao abrir ({exc.strerror or exc})")
        finally:
            if device is not None:
                try:
                    device.close()
                except OSError:
                    pass

    if not matches:
        raise ControllerNotFoundError(
            f"Controle físico '{ident.name}' ({ident.vendor:04x}:{ident.product:04x}) não encontrado. "
            f"Dispositivos inspecionados: {len(rejected)}."
        )
    if len(matches) > 1:
        paths = [m.path for m in matches]
        raise AmbiguousControllerError(
            f"Identificação ambígua: {len(matches)} dispositivos compatíveis encontrados: {paths}"
        )
    return matches[0]


def configure_monotonic_clock(
    device: InputDeviceLike,
    *,
    ioctl_fn: Callable[[int, int, bytes], object] = fcntl.ioctl,
) -> None:
    """Configura CLOCK_MONOTONIC exclusivamente neste descritor (sem EVIOCGRAB)."""
    ioctl_fn(device.fd, EVIOCSCLOCKID, struct.pack("i", time.CLOCK_MONOTONIC))


def _default_clock_ns() -> int:
    return time.clock_gettime_ns(time.CLOCK_MONOTONIC)


class PhysicalControllerRecorder:
    """Captura eventos nativos e snapshots periódicos a 120 Hz do controle físico."""

    def __init__(
        self,
        config: ControllerConfig | None = None,
        *,
        device_paths_fn: Callable[[], Iterable[str]] = list_devices,
        open_device_fn: Callable[[str], InputDeviceLike] = InputDevice,
        ioctl_fn: Callable[[int, int, bytes], object] = fcntl.ioctl,
        clock_ns_fn: Callable[[], int] = _default_clock_ns,
        use_selector: bool = True,
        on_disconnect: Callable[[str], None] | None = None,
    ) -> None:
        self.config = config or ControllerConfig()
        self._device_paths_fn = device_paths_fn
        self._open_device_fn = open_device_fn
        self._ioctl_fn = ioctl_fn
        self._clock_ns = clock_ns_fn
        self._use_selector = use_selector
        self._on_disconnect = on_disconnect

        self.queue: queue.Queue[ActionRecord] = queue.Queue(maxsize=self.config.queue_maxsize)
        self.discovered: DiscoveredController | None = None
        self._device: InputDeviceLike | None = None

        self._state_lock = threading.Lock()
        self._action_id_lock = threading.Lock()
        self._next_action_id = 0
        self._syn_group_id = 0

        self._raw_axes: dict[str, int] = {}
        self._axis_updated_ns: dict[str, int] = {}
        self._state_valid = False
        self._state_invalid_reason: str | None = None

        # Canal garantido para marcadores críticos de integridade (overflow, disconnect)
        self._critical_lock = threading.Lock()
        self._critical_records: list[ActionRecord] = []
        self._pending_overflow_count = 0
        self._pending_overflow_first_ns: int | None = None
        self._critical_dropped_count = 0
        # Force Feedback: fluxo próprio e limitado, fora de action_id e da integridade das ações.
        self._feedback: deque[tuple[object, int]] = deque()
        self._feedback_dropped_count = 0
        # Indicador persistente: nunca é limpo por ressincronização nem por drenagem.
        self.integrity = IntegrityLedger()

        # Buffer de agrupamento até SYN_REPORT (exclusivo da thread leitora)
        self._pending_events: list[tuple[object, int]] = []
        self._pending_axis_values: dict[str, int] = {}
        self._pending_axis_ts: dict[str, int] = {}
        self._awaiting_syn_after_drop = False

        # Controle de ciclo de vida
        self._stop_event = threading.Event()
        self._started = False  # True até o término dos produtores ser confirmado
        self._closed = False
        self._wakeup_r: int | None = None
        self._wakeup_w: int | None = None
        self._event_thread: threading.Thread | None = None
        self._snapshot_thread: threading.Thread | None = None

        # Primeira falha de cada produtor (no máximo duas entradas). Independe das filas
        # e do limite de evidências do ledger; nunca é limpa.
        self._producer_failures: dict[str, dict] = {}

        # Telemetria / métricas de integridade
        self._start_ns: int | None = None
        self._stop_ns: int | None = None
        self._native_events_count = 0
        self._axis_events_count = 0
        self._other_events_count = 0
        self._snapshots_count = 0
        self._initial_snapshots_count = 0
        self._resync_snapshots_count = 0
        self._syn_report_count = 0
        self._syn_dropped_count = 0
        self._kernel_ts_regressions = 0
        self._last_kernel_ts_ns: int | None = None
        self._queue_overflow_count = 0
        self._dropped_events_count = 0
        self._dropped_snapshots_count = 0
        self._last_overflow_ns: int | None = None
        self._missed_deadlines_count = 0
        self._snapshot_intervals_ns = NsHistogram()
        self._snapshot_jitters_ns = NsHistogram()
        self._snapshot_abs_jitters_ns = NsHistogram()
        self._event_receive_latencies_ns = NsHistogram()
        self._last_snapshot_ns: int | None = None
        self._disconnected = False
        self._disconnect_error: str | None = None
        self._disconnect_ns: int | None = None

    def open(self) -> DiscoveredController:
        """Descobre, abre sem exclusividade, configura CLOCK_MONOTONIC e lê estado inicial."""
        if self._device is not None:
            assert self.discovered is not None
            return self.discovered

        discovered = discover_physical_controller(
            self.config.identity,
            device_paths_fn=self._device_paths_fn,
            open_device_fn=self._open_device_fn,
        )
        device = self._open_device_fn(discovered.path)
        try:
            ok, reason = is_matching_physical_controller(device, self.config.identity)
            if not ok:
                raise ControllerError(f"O dispositivo mudou durante a abertura: {reason}")
            configure_monotonic_clock(device, ioctl_fn=self._ioctl_fn)
            # Drena eventos acumulados antes da troca de relógio
            self._drain_pending_device_queue(device)
            self._device = device
            self.discovered = _build_discovered(device)
            self._read_and_commit_initial_state()
            return self.discovered
        except BaseException:
            try:
                device.close()
            except OSError:
                pass
            self._device = None
            raise

    @staticmethod
    def _drain_pending_device_queue(device: InputDeviceLike) -> None:
        while True:
            try:
                ev = device.read_one()
            except BlockingIOError:
                break
            if ev is None:
                break

    def _read_and_commit_initial_state(self) -> None:
        assert self._device is not None
        query_start_ns = self._clock_ns()
        raw_axes = {
            axis_name: int(self._device.absinfo(code).value)
            for axis_name, code in FLIGHT_AXES.items()
        }
        with self._state_lock:
            init_ns = self._clock_ns()
            span_ns = max(0, init_ns - query_start_ns)
            self._raw_axes = dict(raw_axes)
            self._axis_updated_ns = {name: init_ns for name in FLIGHT_AXES}
            self._state_valid = True
            self._state_invalid_reason = None
            self._start_ns = init_ns
            self._last_snapshot_ns = init_ns

        rec = self._make_record(
            timestamp_ns=init_ns,
            record_type="snapshot",
            record_subtype="initial_snapshot",
            event_type=None,
            event_code=None,
            event_value=None,
            raw_axes=dict(raw_axes),
            axis_updated_ns={name: init_ns for name in FLIGHT_AXES},
            kernel_timestamp_ns=None,
            received_ns=init_ns,
            snapshot_timestamp_ns=init_ns,
            state_valid=True,
            syn_group_id=0,
            invalid_reason=None,
            syn_group_end=True,
            acquisition_span_ns=span_ns,
        )
        self._initial_snapshots_count += 1
        self._snapshots_count += 1
        self._emit(rec)

    def start(self) -> DiscoveredController:
        """Inicia as threads de leitura de eventos nativos e de snapshots periódicos."""
        if self._started:
            assert self.discovered is not None
            return self.discovered
        if self._closed:
            raise ControllerError("Recorder já foi encerrado e não pode ser reiniciado.")

        discovered = self.open()
        self._stop_event.clear()

        if self._use_selector:
            self._wakeup_r, self._wakeup_w = os.pipe()
            os.set_blocking(self._wakeup_r, False)
            os.set_blocking(self._wakeup_w, False)

        self._event_thread = threading.Thread(
            target=self._run_producer,
            args=("events", self._event_loop),
            name="neuropilot-controller-events",
            daemon=True,
        )
        self._snapshot_thread = threading.Thread(
            target=self._run_producer,
            args=("snapshots", self._snapshot_loop),
            name="neuropilot-controller-snapshots",
            daemon=True,
        )
        self._started = True
        self._event_thread.start()
        self._snapshot_thread.start()
        return discovered

    def stop(self, timeout: float = 3.0) -> None:
        """Solicita o encerramento e só retorna após o término de todos os produtores.

        Se algum produtor continuar ativo, registra a falha de forma persistente e lança
        ControllerShutdownError. O recorder segue não encerrado: chame stop() novamente.
        drain_records() continua disponível para diagnóstico.

        O retorno normal confirma apenas o término das threads, não o sucesso da captura:
        consulte termination_status e a evidência de integridade.
        """
        if not self._started and self._stop_event.is_set():
            return
        self._stop_event.set()
        if self._stop_ns is None:
            self._stop_ns = self._clock_ns()
        self._signal_wakeup()

        current = threading.current_thread()
        producers = [t for t in (self._event_thread, self._snapshot_thread) if t is not None]
        for thread in producers:
            if thread is not current and thread.is_alive():
                thread.join(timeout=timeout)
        if current in producers:
            raise ControllerShutdownError("stop() chamado por um produtor não confirma o encerramento.")
        alive = [t.name for t in producers if t.is_alive()]
        if alive:
            self.integrity.record("shutdown_timeout", {"threads": alive, "timeout_s": timeout})
            raise ControllerShutdownError(f"Produtores ainda ativos após {timeout} s: {alive}")
        self._started = False
        self._record_incomplete_group()

    def _record_incomplete_group(self) -> None:
        """Eventos recebidos sem SYN_REPORT: perda de integridade, nunca estado de controle.

        Chamado só com os produtores quiescentes. Nada é consolidado nem recebe timestamp
        artificial; a evidência retém no máximo os primeiros eventos originais.
        """
        pending, self._pending_events = self._pending_events, []
        self._pending_axis_values = {}
        self._pending_axis_ts = {}
        if not pending:
            return
        self.integrity.record("incomplete_syn_group", {
            "events_total": len(pending),
            "events": [
                {"type": int(e.type), "code": int(e.code), "value": int(e.value),
                 "kernel_ns": int(e.sec) * 1_000_000_000 + int(e.usec) * 1_000,
                 "received_ns": rx_ns}
                for e, rx_ns in pending[:MAX_INCOMPLETE_EVENTS]
            ],
        })
        with self._state_lock:
            self._state_valid = False
            self._state_invalid_reason = "incomplete_syn_group"
        logger.warning("Grupo de eventos sem SYN_REPORT no encerramento: %d evento(s).", len(pending))

    @property
    def stop_requested(self) -> bool:
        return self._stop_event.is_set()

    @property
    def stop_confirmed(self) -> bool:
        """True somente quando não há produtor iniciado sem término confirmado."""
        return not self._started

    @property
    def producer_failures(self) -> dict[str, dict]:
        """Produtores encerrados por exceção inesperada (cópia)."""
        return {name: dict(failure) for name, failure in list(self._producer_failures.items())}

    @property
    def termination_status(self) -> str:
        """not_started, running, shutdown_pending, stopped ou producer_failed."""
        if self._event_thread is None:
            return "not_started"
        if self._started:
            return "shutdown_pending" if self.stop_requested else "running"
        return "producer_failed" if self._producer_failures else "stopped"

    def close(self) -> None:
        """Encerra threads e libera descritores de forma idempotente.

        Propaga ControllerShutdownError sem liberar recursos em uso por produtores.
        """
        if self._closed:
            return
        self.stop()
        self._closed = True
        for fd_attr in ("_wakeup_r", "_wakeup_w"):
            fd = getattr(self, fd_attr)
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
                setattr(self, fd_attr, None)
        if self._device is not None:
            try:
                self._device.close()
            except OSError:
                pass
            self._device = None

    def __enter__(self) -> PhysicalControllerRecorder:
        self.start()
        return self

    def __exit__(self, _exc_type, _exc, _tb) -> None:
        self.close()

    def _run_producer(self, producer: str, loop: Callable[[], None]) -> None:
        """Ponto de entrada das threads produtoras: nenhuma termina em silêncio por exceção."""
        try:
            loop()
        except BaseException as exc:  # inclui SystemExit, que mataria a thread sem aviso
            self._handle_producer_failure(producer, exc)

    def _handle_producer_failure(self, producer: str, exc: BaseException) -> None:
        try:
            now_ns = self._clock_ns()
        except Exception:  # o próprio relógio injetado pode ser a causa
            now_ns = _default_clock_ns()
        failure = {
            "producer": producer,
            "timestamp_ns": now_ns,
            "exception_type": type(exc).__name__,
        }
        # Evidência primeiro: nada abaixo pode impedir a rejeição da sessão.
        self.integrity.record("producer_failure", failure)
        # Mesmo lock da ressincronização: depois daqui o estado não volta a ser válido.
        with self._state_lock:
            self._producer_failures.setdefault(producer, failure)
            self._state_valid = False
            self._state_invalid_reason = "producer_failure"
        self._stop_event.set()
        self._signal_wakeup()
        logger.error("Produtor '%s' do controle encerrado por exceção.", producer, exc_info=exc)

    def _signal_wakeup(self) -> None:
        if self._wakeup_w is not None:
            try:
                os.write(self._wakeup_w, b"x")
            except OSError:
                pass

    def _next_id(self) -> int:
        with self._action_id_lock:
            aid = self._next_action_id
            self._next_action_id += 1
            return aid

    def _make_record(
        self,
        *,
        timestamp_ns: int,
        record_type: str,
        record_subtype: str,
        event_type: int | None,
        event_code: int | None,
        event_value: int | None,
        raw_axes: dict[str, int],
        axis_updated_ns: dict[str, int],
        kernel_timestamp_ns: int | None,
        received_ns: int,
        snapshot_timestamp_ns: int | None,
        state_valid: bool,
        syn_group_id: int,
        invalid_reason: str | None = None,
        syn_group_end: bool | None = True,
        syn_report_timestamp_ns: int | None = None,
        acquisition_span_ns: int = 0,
    ) -> ActionRecord:
        # Eixo não observado permanece None: sem valor sentinela nem normalização.
        calibrations = self.config.calibration.axes_map()
        raw = {name: raw_axes.get(name) for name in FLIGHT_AXES}
        norm = {
            name: None if value is None else calibrations[name].normalize(value)
            for name, value in raw.items()
        }
        updated = {name: axis_updated_ns.get(name) for name in FLIGHT_AXES}
        return ActionRecord(
            session_id=self.config.session_id,
            action_id=self._next_id(),
            timestamp_ns=timestamp_ns,
            record_type=record_type,
            record_subtype=record_subtype,
            event_type=event_type,
            event_code=event_code,
            event_value=event_value,
            throttle_raw=raw["throttle"],
            yaw_raw=raw["yaw"],
            pitch_raw=raw["pitch"],
            roll_raw=raw["roll"],
            throttle=norm["throttle"],
            yaw=norm["yaw"],
            pitch=norm["pitch"],
            roll=norm["roll"],
            kernel_timestamp_ns=kernel_timestamp_ns,
            received_ns=received_ns,
            snapshot_timestamp_ns=snapshot_timestamp_ns,
            throttle_updated_ns=updated["throttle"],
            yaw_updated_ns=updated["yaw"],
            pitch_updated_ns=updated["pitch"],
            roll_updated_ns=updated["roll"],
            state_valid=state_valid,
            syn_group_id=syn_group_id,
            invalid_reason=invalid_reason,
            syn_group_end=syn_group_end,
            syn_report_timestamp_ns=syn_report_timestamp_ns,
            acquisition_span_ns=acquisition_span_ns,
        )

    def _build_pending_overflow_marker(self) -> ActionRecord | None:
        with self._critical_lock:
            if self._pending_overflow_count <= 0:
                return None
            dropped_n = self._pending_overflow_count
            first_ns = self._pending_overflow_first_ns
            self._pending_overflow_count = 0
            self._pending_overflow_first_ns = None

        with self._state_lock:
            now_ns = self._clock_ns()
            raw_copy = dict(self._raw_axes)
            upd_copy = dict(self._axis_updated_ns)
            group_id = self._syn_group_id

        ov_ts = now_ns if first_ns is None else first_ns
        return self._make_record(
            timestamp_ns=ov_ts,
            record_type="event",
            record_subtype="queue_overflow",
            event_type=None,
            event_code=None,
            event_value=dropped_n,
            raw_axes=raw_copy,
            axis_updated_ns=upd_copy,
            kernel_timestamp_ns=None,
            received_ns=now_ns,
            snapshot_timestamp_ns=None,
            state_valid=False,
            syn_group_id=group_id,
            invalid_reason="queue_overflow",
            syn_group_end=True,
        )

    def _emit_critical(self, record: ActionRecord) -> None:
        """Emite marcador crítico na fila; se saturada, preserva no canal limitado.

        O canal nunca excede max_critical_records. Com ele cheio, um registro é
        descartado, contado e agregado ao overflow pendente; a desconexão desloca o
        registro não-desconexão mais recente (as evidências iniciais permanecem).
        """
        try:
            self.queue.put_nowait(record)
            return
        except queue.Full:
            pass
        with self._critical_lock:
            channel = self._critical_records
            if len(channel) < self.config.max_critical_records:
                channel.append(record)
                return
            lost = record
            if record.record_subtype == "disconnect":
                for index in range(len(channel) - 1, -1, -1):
                    if channel[index].record_subtype != "disconnect":
                        lost = channel.pop(index)
                        channel.append(record)
                        break
            self._critical_dropped_count += 1
            if self._pending_overflow_count == 0:
                self._pending_overflow_first_ns = lost.timestamp_ns
            # Um marcador de overflow descartado devolve a contagem que carregava.
            self._pending_overflow_count += (
                lost.event_value if lost.record_subtype == "queue_overflow" else 1
            )
        self.integrity.record(
            "critical_channel_saturated",
            {"action_id": lost.action_id, "record_subtype": lost.record_subtype},
        )

    def _emit(self, record: ActionRecord) -> bool:
        # Só gera marcador de overflow quando há espaço na fila; enquanto saturada,
        # acumula em O(1) e descarrega garantidamente ao liberar espaço ou em drain_records().
        if self._pending_overflow_count > 0 and not self.queue.full():
            ov_marker = self._build_pending_overflow_marker()
            if ov_marker is not None:
                self._emit_critical(ov_marker)

        try:
            self.queue.put_nowait(record)
            return True
        except queue.Full:
            now_ns = self._clock_ns()
            self._queue_overflow_count += 1
            if record.record_type == "event":
                self._dropped_events_count += 1
            else:
                self._dropped_snapshots_count += 1
            with self._critical_lock:
                if self._pending_overflow_count == 0:
                    self._pending_overflow_first_ns = record.timestamp_ns
                self._pending_overflow_count += 1
            self.integrity.record(
                "queue_overflow",
                {"action_id": record.action_id, "timestamp_ns": record.timestamp_ns},
            )
            if self._last_overflow_ns is None or (now_ns - self._last_overflow_ns) >= 1_000_000_000:
                logger.warning(
                    "Overflow na fila do controle físico (total descartado: %d).",
                    self._queue_overflow_count,
                )
            self._last_overflow_ns = now_ns
            return False

    def current_state_snapshot(self) -> tuple[dict[str, int], dict[str, int], bool]:
        """Retorna cópia atômica do último estado consolidado pós-SYN_REPORT."""
        with self._state_lock:
            return dict(self._raw_axes), dict(self._axis_updated_ns), self._state_valid

    def process_input_event(self, event: object, received_ns: int | None = None) -> None:
        """Processa um único evento evdev respeitando agrupamento SYN_REPORT e SYN_DROPPED."""
        rx_ns = self._clock_ns() if received_ns is None else received_ns
        ev_type = int(event.type)
        ev_code = int(event.code)
        ev_value = int(event.value)
        kernel_ts_ns = int(event.sec) * 1_000_000_000 + int(event.usec) * 1_000

        if ev_type in (ecodes.EV_FF, ecodes.EV_FF_STATUS):
            if len(self._feedback) < self.config.feedback_queue_maxsize:
                self._feedback.append((event, rx_ns))
            else:
                self._feedback_dropped_count += 1
            return

        if ev_type == ecodes.EV_SYN:
            if ev_code == ecodes.SYN_DROPPED:
                self._handle_syn_dropped(kernel_ts_ns=kernel_ts_ns, received_ns=rx_ns)
                return
            if ev_code == ecodes.SYN_REPORT:
                if self._awaiting_syn_after_drop:
                    self._resync_after_drop()
                    return
                self._commit_syn_report(received_ns=rx_ns, syn_report_ts_ns=kernel_ts_ns)
                return
            return

        if self._awaiting_syn_after_drop:
            # Conforme protocolo evdev do Linux, descartar eventos parciais até o SYN_REPORT
            return

        if ev_type in (ecodes.EV_ABS, ecodes.EV_KEY):
            self._pending_events.append((event, rx_ns))
            if ev_type == ecodes.EV_ABS and ev_code in ECODE_TO_AXIS:
                axis_name = ECODE_TO_AXIS[ev_code]
                self._pending_axis_values[axis_name] = ev_value
                self._pending_axis_ts[axis_name] = kernel_ts_ns

    def _commit_syn_report(self, *, received_ns: int, syn_report_ts_ns: int | None = None) -> None:
        self._syn_report_count += 1
        if not self._pending_events:
            return

        with self._state_lock:
            self._syn_group_id += 1
            group_id = self._syn_group_id
            for axis_name, val in self._pending_axis_values.items():
                self._raw_axes[axis_name] = val
            for axis_name, ts in self._pending_axis_ts.items():
                self._axis_updated_ns[axis_name] = ts
            committed_raw = dict(self._raw_axes)
            committed_updated = dict(self._axis_updated_ns)
            state_valid = self._state_valid
            invalid_reason = self._state_invalid_reason

        pending = self._pending_events
        self._pending_events = []
        self._pending_axis_values = {}
        self._pending_axis_ts = {}

        last_idx = len(pending) - 1
        for idx, (ev, ev_rx_ns) in enumerate(pending):
            ev_type = int(ev.type)
            ev_code = int(ev.code)
            ev_value = int(ev.value)
            kernel_ts_ns = int(ev.sec) * 1_000_000_000 + int(ev.usec) * 1_000

            if self._last_kernel_ts_ns is not None and kernel_ts_ns < self._last_kernel_ts_ns:
                self._kernel_ts_regressions += 1
            self._last_kernel_ts_ns = kernel_ts_ns
            self._event_receive_latencies_ns.add(ev_rx_ns - kernel_ts_ns)

            is_flight_axis = ev_type == ecodes.EV_ABS and ev_code in ECODE_TO_AXIS
            self._native_events_count += 1
            if is_flight_axis:
                self._axis_events_count += 1
                subtype = "axis_event"
            else:
                self._other_events_count += 1
                subtype = "other_event"

            rec = self._make_record(
                timestamp_ns=kernel_ts_ns,
                record_type="event",
                record_subtype=subtype,
                event_type=ev_type,
                event_code=ev_code,
                event_value=ev_value,
                raw_axes=committed_raw,
                axis_updated_ns=committed_updated,
                kernel_timestamp_ns=kernel_ts_ns,
                received_ns=ev_rx_ns,
                snapshot_timestamp_ns=None,
                state_valid=state_valid,
                syn_group_id=group_id,
                invalid_reason=invalid_reason,
                syn_group_end=(idx == last_idx),
                syn_report_timestamp_ns=syn_report_ts_ns,
            )
            self._emit(rec)

    def _handle_syn_dropped(self, *, kernel_ts_ns: int, received_ns: int) -> None:
        self._syn_dropped_count += 1
        self.integrity.record("syn_dropped", {"timestamp_ns": kernel_ts_ns})
        self._pending_events.clear()
        self._pending_axis_values.clear()
        self._pending_axis_ts.clear()
        self._awaiting_syn_after_drop = True

        with self._state_lock:
            self._state_valid = False
            self._state_invalid_reason = "syn_dropped_invalidation"
            raw_copy = dict(self._raw_axes)
            updated_copy = dict(self._axis_updated_ns)
            group_id = self._syn_group_id

        logger.warning("SYN_DROPPED detectado no controle físico; estado invalidado até ressincronização.")
        rec = self._make_record(
            timestamp_ns=kernel_ts_ns,
            record_type="event",
            record_subtype="syn_dropped",
            event_type=ecodes.EV_SYN,
            event_code=ecodes.SYN_DROPPED,
            event_value=0,
            raw_axes=raw_copy,
            axis_updated_ns=updated_copy,
            kernel_timestamp_ns=kernel_ts_ns,
            received_ns=received_ns,
            snapshot_timestamp_ns=None,
            state_valid=False,
            syn_group_id=group_id,
            invalid_reason="syn_dropped_invalidation",
            syn_group_end=True,
        )
        self._emit_critical(rec)

    def _resync_after_drop(self, *, resync_ns: int | None = None) -> None:
        if self._device is None:
            return
        query_start_ns = self._clock_ns()
        raw_axes = {
            axis_name: int(self._device.absinfo(code).value)
            for axis_name, code in FLIGHT_AXES.items()
        }
        # Commit e emissão sob o mesmo lock do tratador de falha: ou o resync precede a
        # falha terminal por inteiro, ou não acontece (mesmo com absinfo() iniciado antes).
        with self._state_lock:
            if self._producer_failures:
                return
            ts_ns = self._clock_ns() if resync_ns is None else resync_ns
            span_ns = max(0, ts_ns - query_start_ns)
            self._syn_group_id += 1
            self._raw_axes = dict(raw_axes)
            self._axis_updated_ns = {name: ts_ns for name in FLIGHT_AXES}
            self._state_valid = True
            self._state_invalid_reason = None
            self._awaiting_syn_after_drop = False

            rec = self._make_record(
                timestamp_ns=ts_ns,
                record_type="snapshot",
                record_subtype="resync_snapshot",
                event_type=None,
                event_code=None,
                event_value=None,
                raw_axes=dict(raw_axes),
                axis_updated_ns={name: ts_ns for name in FLIGHT_AXES},
                kernel_timestamp_ns=None,
                received_ns=ts_ns,
                snapshot_timestamp_ns=ts_ns,
                state_valid=True,
                syn_group_id=self._syn_group_id,
                invalid_reason=None,
                syn_group_end=True,
                acquisition_span_ns=span_ns,
            )
            self._resync_snapshots_count += 1
            self._snapshots_count += 1
            self._emit_critical(rec)
        logger.info("Estado do controle físico ressincronizado após SYN_DROPPED via EVIOCGABS.")

    def _handle_disconnect(self, exc: OSError) -> None:
        if self._stop_event.is_set():
            return
        err_msg = f"{exc.strerror or exc} (errno={exc.errno})"
        with self._state_lock:
            now_ns = self._clock_ns()
            self._state_valid = False
            self._state_invalid_reason = "controller_disconnected"
            raw_copy = dict(self._raw_axes)
            updated_copy = dict(self._axis_updated_ns)
            group_id = self._syn_group_id
        self._disconnected = True
        self._disconnect_ns = now_ns
        self._disconnect_error = err_msg
        logger.error("Desconexão do controle físico detectada: %s", self._disconnect_error)

        disc_rec = self._make_record(
            timestamp_ns=now_ns,
            record_type="event",
            record_subtype="disconnect",
            event_type=None,
            event_code=None,
            event_value=exc.errno,
            raw_axes=raw_copy,
            axis_updated_ns=updated_copy,
            kernel_timestamp_ns=None,
            received_ns=now_ns,
            snapshot_timestamp_ns=None,
            state_valid=False,
            syn_group_id=group_id,
            invalid_reason="controller_disconnected",
            syn_group_end=True,
        )
        self._emit_critical(disc_rec)

        self._stop_event.set()
        self._signal_wakeup()
        if self._on_disconnect is not None:
            try:
                self._on_disconnect(self._disconnect_error)
            except Exception:
                logger.exception("Erro no callback on_disconnect.")

    def _read_available_events(self) -> None:
        assert self._device is not None
        try:
            events = list(self._device.read())
        except BlockingIOError:
            return
        except OSError as exc:
            if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                return
            self._handle_disconnect(exc)
            return

        rx_ns = self._clock_ns()
        for ev in events:
            self.process_input_event(ev, received_ns=rx_ns)

    def _event_loop(self) -> None:
        assert self._device is not None
        if not self._use_selector:
            while not self._stop_event.is_set():
                self._read_available_events()
                if not self._stop_event.is_set():
                    self._stop_event.wait(0.002)
            return

        selector = selectors.DefaultSelector()
        try:
            selector.register(self._device.fd, selectors.EVENT_READ, data="device")
            if self._wakeup_r is not None:
                selector.register(self._wakeup_r, selectors.EVENT_READ, data="wakeup")
            while not self._stop_event.is_set():
                try:
                    ready = selector.select(timeout=0.05)
                except OSError as exc:
                    self._handle_disconnect(exc)
                    break
                for key, _mask in ready:
                    if key.data == "wakeup":
                        try:
                            os.read(key.fileobj, 1024)
                        except OSError:
                            pass
                        return
                    if key.data == "device":
                        self._read_available_events()
                        if self._stop_event.is_set():
                            return
        finally:
            selector.close()

    def step_snapshot_schedule(
        self,
        *,
        base_ns: int,
        slot_index: int,
        now_ns: int | None = None,
    ) -> int:
        """Executa um passo determinístico do agendador de snapshots com deadlines absolutos.

        Captura timestamp e estado sob o mesmo _state_lock (P0-1), impedindo que um snapshot
        carregue atualizações de eixos posteriores ao seu próprio timestamp.
        """
        with self._state_lock:
            snap_ns = self._clock_ns() if now_ns is None else now_ns
            raw_axes = dict(self._raw_axes)
            axis_updated_ns = dict(self._axis_updated_ns)
            state_valid = self._state_valid
            syn_group_id = self._syn_group_id
            invalid_reason = self._state_invalid_reason

        hz = self.config.snapshot_hz
        current_slot = ((snap_ns - base_ns) * hz) // 1_000_000_000
        if current_slot > slot_index:
            missed = current_slot - slot_index
            self._missed_deadlines_count += missed
            slot_index = current_slot

        deadline_ns = base_ns + (slot_index * 1_000_000_000) // hz
        jitter_ns = snap_ns - deadline_ns
        self._snapshot_jitters_ns.add(jitter_ns)
        self._snapshot_abs_jitters_ns.add(abs(jitter_ns))

        if self._last_snapshot_ns is not None:
            self._snapshot_intervals_ns.add(snap_ns - self._last_snapshot_ns)
        self._last_snapshot_ns = snap_ns

        rec = self._make_record(
            timestamp_ns=snap_ns,
            record_type="snapshot",
            record_subtype="periodic_snapshot",
            event_type=None,
            event_code=None,
            event_value=None,
            raw_axes=raw_axes,
            axis_updated_ns=axis_updated_ns,
            kernel_timestamp_ns=None,
            received_ns=snap_ns,
            snapshot_timestamp_ns=snap_ns,
            state_valid=state_valid,
            syn_group_id=syn_group_id,
            invalid_reason=invalid_reason,
            syn_group_end=True,
        )
        self._snapshots_count += 1
        self._emit(rec)
        return slot_index + 1

    def _snapshot_loop(self) -> None:
        hz = self.config.snapshot_hz
        base_ns = self._start_ns if self._start_ns is not None else self._clock_ns()
        slot_index = 1

        while not self._stop_event.is_set():
            target_ns = base_ns + (slot_index * 1_000_000_000) // hz
            now_ns = self._clock_ns()
            while now_ns < target_ns and not self._stop_event.is_set():
                remaining_s = (target_ns - now_ns) / 1e9
                if self._stop_event.wait(remaining_s):
                    break
                now_ns = self._clock_ns()
            if self._stop_event.is_set():
                break
            # Passa now_ns=None para que timestamp e cópia do estado ocorram sob o mesmo _state_lock
            slot_index = self.step_snapshot_schedule(
                base_ns=base_ns,
                slot_index=slot_index,
                now_ns=None,
            )

    def drain_queue(self) -> list[ActionRecord]:
        """Drena todos os registros atualmente disponíveis na fila principal sem bloquear."""
        items: list[ActionRecord] = []
        while True:
            try:
                items.append(self.queue.get_nowait())
            except queue.Empty:
                break
        return items

    def drain_records(self) -> list[ActionRecord]:
        """Drena a fila principal e garante entrega de marcadores críticos (overflow/disconnect)."""
        items = self.drain_queue()
        ov_marker = self._build_pending_overflow_marker()
        if ov_marker is not None:
            items.append(ov_marker)
        with self._critical_lock:
            if self._critical_records:
                items.extend(self._critical_records)
                self._critical_records.clear()
        items.sort(key=lambda r: r.action_id)
        return items

    def drain_feedback(self) -> list[tuple[object, int]]:
        """Eventos EV_FF/EV_FF_STATUS originais com o instante de recebimento."""
        items: list[tuple[object, int]] = []
        while self._feedback:
            items.append(self._feedback.popleft())
        return items

    @property
    def feedback_dropped_count(self) -> int:
        return self._feedback_dropped_count

    def feedback_capabilities(self) -> dict | None:
        """Capacidades do dispositivo já aberto; None se indisponíveis."""
        if self._device is None:
            return None
        try:
            return self._device.capabilities(absinfo=False)
        except OSError:
            return None

    def stats(self) -> dict:
        """Retorna métricas de integridade, latência, jitter e saúde da captura."""
        end_ns = self._stop_ns if self._stop_ns is not None else self._clock_ns()
        duration_s = (
            (end_ns - self._start_ns) / 1e9
            if self._start_ns is not None and end_ns > self._start_ns
            else 0.0
        )
        periodic_count = (
            self._snapshots_count - self._initial_snapshots_count - self._resync_snapshots_count
        )
        effective_hz = periodic_count / duration_s if duration_s > 0 else 0.0

        with self._state_lock:
            state_valid = self._state_valid

        total_scheduled_slots = periodic_count + self._missed_deadlines_count
        missed_pct = (
            (self._missed_deadlines_count / total_scheduled_slots) * 100.0
            if total_scheduled_slots > 0
            else 0.0
        )

        return {
            "session_id": self.config.session_id,
            "target_snapshot_hz": self.config.snapshot_hz,
            "effective_snapshot_hz": round(effective_hz, 3),
            "duration_s": round(duration_s, 4),
            "native_events_count": self._native_events_count,
            "axis_events_count": self._axis_events_count,
            "other_events_count": self._other_events_count,
            "snapshots_count": self._snapshots_count,
            "initial_snapshots_count": self._initial_snapshots_count,
            "periodic_snapshots_count": periodic_count,
            "resync_snapshots_count": self._resync_snapshots_count,
            "syn_report_count": self._syn_report_count,
            "syn_dropped_count": self._syn_dropped_count,
            "kernel_ts_regressions": self._kernel_ts_regressions,
            "queue_overflow_count": self._queue_overflow_count,
            "dropped_events_count": self._dropped_events_count,
            "dropped_snapshots_count": self._dropped_snapshots_count,
            "critical_records_dropped_count": self._critical_dropped_count,
            "stop_requested": self.stop_requested,
            "stop_confirmed": self.stop_confirmed,
            "termination_status": self.termination_status,
            "producer_failures": self.producer_failures,
            # producers_stopped é lido antes do ledger: falha posterior não passa despercebida.
            "integrity": {"producers_stopped": self.stop_confirmed, **self.integrity.to_dict()},
            "missed_deadlines_count": self._missed_deadlines_count,
            "missed_deadlines_pct": round(missed_pct, 4),
            "snapshot_interval_ms": self._snapshot_intervals_ns.summary_ms(),
            "snapshot_jitter_ms": self._snapshot_jitters_ns.summary_ms(),
            "snapshot_abs_jitter_ms": self._snapshot_abs_jitters_ns.summary_ms(),
            # Sem arredondamento de apresentação: é o que o validador compara.
            "snapshot_abs_jitter_ns": self._snapshot_abs_jitters_ns.summary_ns(),
            "event_receive_latency_ms": self._event_receive_latencies_ns.summary_ms(),
            "disconnected": self._disconnected,
            "disconnect_error": self._disconnect_error,
            "disconnect_ns": self._disconnect_ns,
            "state_valid": state_valid,
        }

    def metadata(self) -> dict:
        """Retorna bloco de metadados do controle e calibração para metadata.json."""
        return {
            "controller": self.discovered.to_metadata_dict() if self.discovered else None,
            "calibration": self.config.calibration.to_metadata_dict(),
            "snapshot_hz": self.config.snapshot_hz,
            "queue_maxsize": self.config.queue_maxsize,
        }
