"""Orquestração de uma sessão (I4-C): aquisição em tempo real e processamento offline.

O recorder é passivo: lê o controle físico sem EVIOCGRAB e não cria controle virtual.
Ao final o validador decide; sem revisão semântica nenhuma sessão é elegível.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace
from datetime import datetime, timezone
import logging
from pathlib import Path
import re
import shutil
import subprocess
import threading
import time
from typing import Callable, Iterable

from evdev import ecodes

from neuropilot.recorder.config import RecorderConfig, SessionPaths, SessionState, WindowRegion
from neuropilot.recorder.contracts import SessionEligibility, evaluate_session_eligibility
from neuropilot.recorder.controller import (
    ActionRecord,
    ControllerShutdownError,
    PhysicalControllerRecorder,
)
from neuropilot.recorder.storage import (
    ACTIONS_SCHEMA,
    DATASET_SCHEMA,
    FEEDBACK_SCHEMA,
    FRAMES_SCHEMA,
    GIB,
    ActionJournal,
    JsonlClockSink,
    ParquetBatchWriter,
    StorageError,
    feedback_record_from_event,
    feedback_summary,
    has_free_space,
    iter_clock_samples,
    iter_rows,
    write_json_atomic,
)
from neuropilot.recorder.sync import (
    ClockMapper,
    FrameRecord,
    SynchronizedSample,
    SyncConfig,
    SyncMetrics,
    build_frame_records,
    synchronize_stream,
)
from neuropilot.recorder.stats import FrameTiming
from neuropilot.recorder import session_guard as guard
from neuropilot.recorder.validator import (
    TERMINAL,
    SEMANTIC_PENDING,
    build_checksums,
    publish_verdict,
    validate_session,
)
from neuropilot.recorder.video import ClockSampler, VideoCapture, VideoFrameSource, build_ffmpeg_command

logger = logging.getLogger(__name__)

_SESSION_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}")


class SessionError(RuntimeError):
    """Pré-condição não atendida; nenhuma sessão foi criada."""


@dataclass(frozen=True)
class SessionOutcome:
    state: SessionState
    session_dir: Path
    stop_reason: str
    rejection_reasons: tuple[str, ...]


def default_session_id() -> str:
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _code_version() -> dict:
    root = Path(__file__).resolve().parents[3]
    try:
        def git(*args: str) -> str:
            return subprocess.run(
                ["git", "-C", str(root), *args], check=True, capture_output=True, text=True, timeout=10
            ).stdout.strip()
        return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}
    except (OSError, subprocess.SubprocessError):
        return {"commit": None, "dirty": None}


class SessionSink:
    """DatasetSink: tabelas em temporários; metadata.json só muda por substituição atômica."""

    def __init__(self, paths: SessionPaths, batch_size: int) -> None:
        self.paths = paths
        self.batch_size = batch_size
        self.journal = ActionJournal(paths.actions_journal)
        self.actions = ParquetBatchWriter(paths.actions, ACTIONS_SCHEMA, batch_size=batch_size)
        self.actions_written = 0

    def write_actions(self, actions: Iterable[ActionRecord]) -> None:
        batch = list(actions)
        self.journal.write_batch(batch)  # primeiro o diário: é o que sobrevive a uma queda
        for record in batch:
            self.actions.add(record)
        self.actions_written += len(batch)

    def close_actions(self) -> None:
        try:
            self.actions.close()
        finally:
            self.journal.close()

    def write_frames(self, frames: Iterable[FrameRecord]) -> None:
        with ParquetBatchWriter(self.paths.frames, FRAMES_SCHEMA, batch_size=self.batch_size) as out:
            for frame in frames:
                out.add(frame)

    def write_samples(self, samples: Iterable[SynchronizedSample]) -> None:
        with ParquetBatchWriter(self.paths.dataset, DATASET_SCHEMA, batch_size=self.batch_size) as out:
            for sample in samples:
                out.add(sample)

    def publish(self, eligibility: SessionEligibility, metadata: dict) -> SessionState:
        write_json_atomic(
            self.paths.metadata,
            {
                **metadata,
                "eligible_for_training": eligibility.eligible,
                "rejection_reasons": list(eligibility.reasons),
            },
        )
        return SessionState(metadata["session_status"])


class FeedbackStream:
    """feedback.parquet isolado: qualquer falha é diagnosticada e não derruba a sessão."""

    def __init__(self, path: Path, session_id: str, batch_size: int) -> None:
        self.session_id = session_id
        self.observed = 0
        self.failures: list[str] = []
        self._next_id = 0
        self._writer = None
        try:
            self._writer = ParquetBatchWriter(path, FEEDBACK_SCHEMA, batch_size=batch_size)
        except StorageError as exc:
            self._fail(exc)

    def _fail(self, exc: Exception) -> None:
        self.failures.append(f"{type(exc).__name__}: {exc}")
        self._writer = None
        logger.warning("Fluxo de Force Feedback comprometido: %s", exc)

    def add(self, events: list[tuple[object, int]]) -> None:
        for event, received_ns in events:
            self.observed += 1
            if self._writer is None:
                continue
            try:
                record = feedback_record_from_event(self.session_id, self._next_id, event, received_ns)
                if record is not None:
                    self._writer.add(record)
                    self._next_id += 1
            except Exception as exc:
                self._fail(exc)

    def close(self) -> None:
        if self._writer is not None:
            try:
                self._writer.close()
            except Exception as exc:
                self._fail(exc)


class RecordingSession:
    """Uma sessão. Dependências externas são injetáveis para testes sem hardware."""

    def __init__(
        self,
        config: RecorderConfig,
        region: WindowRegion,
        *,
        controller_factory: Callable = PhysicalControllerRecorder,
        capture_factory: Callable | None = None,
        sampler_factory: Callable = ClockSampler,
        frame_source_factory: Callable = VideoFrameSource,
        usage_fn: Callable = shutil.disk_usage,
        stop_event: threading.Event | None = None,
        poll_interval_s: float = 0.05,
        video_stall_timeout_s: float = 5.0,
        first_frame_timeout_s: float = 10.0,
        controller_stop_timeouts_s: tuple[float, float] = (3.0, 10.0),
    ) -> None:
        if not _SESSION_ID.fullmatch(config.session_id):
            raise SessionError(f"Nome de sessão inválido: {config.session_id!r}")
        self.config = config
        self.region = region
        self._controller_factory = controller_factory
        self._capture_factory = capture_factory or self._default_capture
        self._sampler_factory = sampler_factory
        self._frame_source_factory = frame_source_factory
        self._usage_fn = usage_fn
        self.stop_event = stop_event or threading.Event()
        self.signal_name: str | None = None
        self._log_handler: logging.Handler | None = None
        self._poll_s = poll_interval_s
        self._stall_s = video_stall_timeout_s
        self._first_frame_s = first_frame_timeout_s
        self._controller_timeouts = controller_stop_timeouts_s
        self.paths = SessionPaths(Path(config.storage.sessions_root) / config.session_id)
        # Motivos de falha operacional (failed), interrupção (interrupted) e demais rejeições.
        self.failures: list[str] = []
        self.interruptions: list[str] = []
        self.rejections: list[str] = []
        self.operator_stop = False

    def request_stop(self, signal_name: str) -> None:
        self.signal_name = self.signal_name or signal_name
        self.stop_event.set()

    def request_operator_stop(self) -> None:
        """Fim normal pedido pelo operador. Não interrompe: o laço o trata como a duração."""
        self.operator_stop = True

    def _default_capture(self, paths: SessionPaths) -> VideoCapture:
        return VideoCapture(
            build_ffmpeg_command(self.config.video, self.region, paths.video),
            showinfo_path=paths.showinfo_raw,
            log_path=paths.recorder_log,
            output_path=paths.video,
        )

    def _note(self, bucket: list[str], reason: str, exc: BaseException | None = None) -> None:
        if exc is not None:
            reason = f"{reason}: {type(exc).__name__}: {exc}"
        if reason not in bucket:
            bucket.append(reason)
            logger.warning("Sessão %s: %s", self.config.session_id, reason)

    def _guard(self, reason: str, action: Callable[[], object]) -> object:
        """Executa uma etapa de encerramento sem impedir as seguintes."""
        try:
            return action()
        except BaseException as exc:
            self._note(self.failures, reason, exc)
            return None

    def _preflight(self):
        root = Path(self.config.storage.sessions_root)
        root.mkdir(parents=True, exist_ok=True)
        if not has_free_space(root, self.config.storage, starting=True, usage_fn=self._usage_fn):
            raise SessionError(
                f"Espaço insuficiente: são necessários {self.config.storage.min_free_start_gib} GiB livres."
            )
        if self.paths.session_dir.exists():
            raise SessionError(f"Sessão já existe: {self.paths.session_dir}")
        controller = self._controller_factory(
            replace(self.config.controller, session_id=self.config.session_id)
        )
        try:
            controller.open()
        except Exception as exc:
            raise SessionError(f"Controle físico indisponível: {exc}") from exc
        return controller

    def run(self) -> SessionOutcome:
        controller = self._preflight()
        self.paths.session_dir.mkdir()
        handler = logging.FileHandler(self.paths.recorder_log, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s"))
        logging.getLogger("neuropilot").addHandler(handler)
        self._log_handler = handler
        try:
            return self._run(controller)
        finally:
            self._close_log()

    def _close_log(self) -> None:
        """Depois disto nada mais escreve em recorder.log; só então ele é selado."""
        handler, self._log_handler = self._log_handler, None
        if handler is not None:
            logging.getLogger("neuropilot").removeHandler(handler)
            handler.close()

    # ---------------------------------------------------------------- Fase A

    def _run(self, controller) -> SessionOutcome:
        self.metadata = {
            "schema_version": self.config.schema_version,
            "session_id": self.config.session_id,
            "session_status": SessionState.RECORDING.value,
            "eligible_for_training": False,
            "rejection_reasons": [SEMANTIC_PENDING],
            "game": None,
            "map": None,
            "mode": None,
            "game_fields_note": "não informados ao recorder",
            "resolution": f"{self.region.width}x{self.region.height}",
            "region": asdict(self.region),
            "target_fps": self.config.video.target_fps,
            "video_config": self.config.video.to_metadata_dict(),
            "clock": {"reference": "CLOCK_MONOTONIC", **asdict(self.config.clock)},
            "duration_requested_s": self.config.duration_s,
            "code_version": _code_version(),
            "started_at": _utc_now(),
        }
        stop_reason = "unexpected_error"
        sink = feedback = capture = sampler = None
        disk_min_free = [None]
        capture_result = None
        controller_stopped = False
        capabilities = None
        try:
            write_json_atomic(self.paths.metadata, self.metadata)
            self.metadata.update(controller.metadata())
            capabilities = controller.feedback_capabilities()
            batch = self.config.storage.parquet_batch_size
            sink = SessionSink(self.paths, batch)
            feedback = FeedbackStream(self.paths.feedback, self.config.session_id, batch)
            sampler = self._sampler_factory(
                JsonlClockSink(self.paths.clock_samples), sample_hz=self.config.clock.sample_hz
            )
            sampler.start()
            controller.start()
            capture = self._capture_factory(self.paths)
            capture.start()
            stop_reason = self._record(controller, capture, sampler, sink, feedback, disk_min_free)
        except StorageError as exc:
            stop_reason = "storage_failure"
            self._note(self.failures, "storage_failure", exc)
        except BaseException as exc:
            self._note(self.failures, "unexpected_error", exc)
        finally:
            # Vídeo primeiro: o controle continua cobrindo até o último frame.
            if capture is not None:
                capture_result = self._guard("video_stop_failed", capture.stop)
            controller_stopped = self._stop_controller(controller)
            if sink is not None:
                self._guard("final_drain_failed", lambda: sink.write_actions(controller.drain_records()))
                self._guard("actions_close_failed", sink.close_actions)
            if feedback is not None:
                feedback.add(controller.drain_feedback())
                feedback.close()
            if sampler is not None and self._guard("clock_stop_failed", sampler.stop) is False:
                self._note(self.failures, f"clock_sampling_failed: {sampler.failure}")

        stats = controller.stats()  # lido somente depois de stop()
        if controller_stopped:
            self._guard("controller_close_failed", controller.close)
        self._classify_capture(stats, capture_result)
        self.metadata.update(
            session_status=SessionState.PROCESSING.value,
            stop_reason=stop_reason,
            signal=self.signal_name,
            ended_at=_utc_now(),
        )
        with (guard.session_lock(self.paths.session_dir, wait=True),
              guard.validation_slot(self.paths.session_dir, wait=True)):
            self._guard("metadata_write_failed", lambda: write_json_atomic(self.paths.metadata, self.metadata))
            return self._process(
                sink, feedback, stats, capture_result, controller_stopped, capabilities,
                controller.feedback_dropped_count, disk_min_free[0], stop_reason,
            )

    def _record(self, controller, capture, sampler, sink, feedback, disk_min_free) -> str:
        """Laço de aquisição; retorna o motivo do encerramento."""
        root = self.paths.session_dir
        started = time.monotonic()
        first_frame_at = None
        frames, progressed_at, disk_checked_at = 0, started, float("-inf")
        while True:
            sink.write_actions(controller.drain_records())
            feedback.add(controller.drain_feedback())
            now = time.monotonic()
            if capture.frames_logged > frames:
                frames, progressed_at = capture.frames_logged, now
                first_frame_at = first_frame_at or now

            if self.stop_event.is_set():
                self._note(self.interruptions, f"interrupted_by_{self.signal_name or 'request'}")
                return "signal"
            if controller.stop_requested:
                return "controller_stopped"  # classificado a partir de stats()
            if controller.integrity.total:
                return "integrity_loss"
            if not capture.running:
                self._note(self.failures, "video_capture_exited")
                return "video_failure"
            if sampler.failure:
                return "clock_failure"
            if first_frame_at is None and now - started > self._first_frame_s:
                self._note(self.failures, "video_no_first_frame")
                return "video_failure"
            if first_frame_at is not None and now - progressed_at > self._stall_s:
                self._note(self.failures, "video_stalled")
                return "video_failure"
            if now - disk_checked_at >= 1.0:
                disk_checked_at = now
                free = self._usage_fn(root).free
                disk_min_free[0] = free if disk_min_free[0] is None else min(free, disk_min_free[0])
                if free < self.config.storage.min_free_stop_gib * GIB:
                    self._note(self.interruptions, "disk_space_low")
                    return "disk_space_low"
            if self.operator_stop and first_frame_at is not None:
                return "operator_stop"
            duration = self.config.duration_s
            if duration is not None and first_frame_at is not None and now - first_frame_at >= duration:
                return "duration_reached"
            self.stop_event.wait(self._poll_s)

    def _stop_controller(self, controller) -> bool:
        """Sem matar threads: se os produtores não encerrarem, nada em uso é liberado."""
        for timeout in self._controller_timeouts:
            try:
                controller.stop(timeout=timeout)
                return True
            except ControllerShutdownError as exc:
                self._note(self.failures, "controller_shutdown_timeout", exc)
            except BaseException as exc:
                self._note(self.failures, "controller_stop_failed", exc)
                break
        return False

    def _classify_capture(self, stats: dict, capture_result) -> None:
        if stats["disconnected"]:
            self._note(self.failures, "controller_disconnected")
        if stats["producer_failures"]:
            self._note(self.failures, "controller_producer_failed")
        for kind in stats["integrity"]["counts_by_type"]:
            self._note(self.rejections, f"capture_{kind}")
        if capture_result is None or not capture_result.ok:
            detail = "sem resultado" if capture_result is None else (
                f"{capture_result.stop_method}, rc={capture_result.returncode}, "
                f"parse_errors={capture_result.parse_errors}, failure={capture_result.failure}"
            )
            self._note(self.failures, f"video_capture_failed: {detail}")

    # ---------------------------------------------------------------- Fase B

    def _process(
        self, sink, feedback, stats, capture_result, controller_stopped, capabilities,
        feedback_lost, disk_min_free, stop_reason,
    ) -> SessionOutcome:
        metrics = SyncMetrics()
        mark = [time.monotonic()]

        def stage(name: str) -> None:  # console apenas: o recorder.log já pode estar selado
            now = time.monotonic()
            logger.info("finalização: %s %.1f s", name, now - mark[0])
            mark[0] = now

        timing = FrameTiming(self.config.video.target_fps)
        clock_summary = None
        consumed = False
        source = None
        if controller_stopped and sink is not None and self.paths.video.exists():
            try:
                mapper = ClockMapper.from_config(
                    iter_clock_samples(self.paths.clock_samples), self.config.clock
                )
                clock_summary = mapper.summary
                source = self._frame_source_factory(
                    self.config.session_id, tolerance_us=self.config.video.max_pts_match_error_us
                )
                sync_config = SyncConfig()

                def frames():
                    raw = source.iter_raw_frames(self.paths)
                    for frame in build_frame_records(
                        raw, clock_mapper=mapper, max_frame_gap_ns=sync_config.max_frame_gap_ns
                    ):
                        timing.add(frame)
                        yield frame

                sink.write_frames(frames())
                stage("frames")
                sink.write_samples(
                    synchronize_stream(
                        (FrameRecord(**row) for row in iter_rows(self.paths.frames, FRAMES_SCHEMA)),
                        (ActionRecord(**row) for row in iter_rows(self.paths.actions, ACTIONS_SCHEMA)),
                        config=sync_config,
                        disconnect_ns=stats["disconnect_ns"],
                        metrics=metrics,
                    )
                )
                consumed = True
                stage("sincronização")
            except BaseException as exc:
                self._note(self.failures, "processing_failed", exc)
        else:
            self._note(self.failures, "processing_skipped")

        self.metadata["session_status"] = SessionState.VALIDATING.value
        self._guard("metadata_write_failed", lambda: write_json_atomic(self.paths.metadata, self.metadata))

        # session_valid só é avaliado aqui, depois do consumo integral.
        eligibility = evaluate_session_eligibility(
            sync_metrics=metrics, stream_consumed_fully=consumed,
            capture_integrity=stats["integrity"],
        )
        for reason in eligibility.reasons:
            self._note(self.rejections, reason)
        if clock_summary is not None and not clock_summary.reliable:
            self._note(self.rejections, f"clock_unreliable: {clock_summary.reason}")

        if self.failures:
            state = SessionState.FAILED
        elif self.interruptions:
            state = SessionState.INTERRUPTED
        elif self.rejections:
            state = SessionState.REJECTED
        else:
            state = SessionState.COMPLETED
        ff_capable = capabilities is not None and ecodes.EV_FF in capabilities
        ff = feedback_summary(
            capabilities=capabilities,
            capture_available=ff_capable or bool(feedback and feedback.observed),
            events_observed=feedback.observed if feedback else 0,
            events_lost=feedback_lost,
            failures=tuple(feedback.failures if feedback else ("fluxo não iniciado",))
            + (("syn_dropped",) if stats["syn_dropped_count"] else ()),
        )
        losses = stats["integrity"]
        self.metadata.update(
            session_status=state.value,
            effective_fps=timing.summary()["effective_fps"],
            force_feedback=ff,
            losses={
                "total": losses["total"],
                "by_type": losses["counts_by_type"],
                "initial_events": losses["initial_events"],
                "truncated": losses["truncated"],
            },
            clock_conversion=None if clock_summary is None else asdict(clock_summary),
        )
        evidence = {
            "schema_version": self.config.schema_version,
            "session_id": self.config.session_id,
            "session_status": state.value,
            "stop_reason": stop_reason,
            "failures": self.failures,
            "interruptions": self.interruptions,
            "rejections": self.rejections,
            "capture": None if capture_result is None else asdict(capture_result),
            "controller": stats,
            "actions_written": 0 if sink is None else sink.actions_written,
            "sync_consumed_fully": consumed,
            "disk_min_free_gib": None if disk_min_free is None else round(disk_min_free / GIB, 2),
            "force_feedback": ff,
            "validation_config": asdict(self.config.validation),
            "checksums": None,
        }
        report = None
        sealed = False
        unverified: list[str] = []
        self._close_log()
        try:
            evidence["checksums"] = build_checksums(self.paths.session_dir)
            write_json_atomic(self.paths.capture_evidence, evidence)
            sealed = True
            stage("checksums")
            report = self._validate()
            stage("validação")
            publish_verdict(self.paths.session_dir, report, metadata=self.metadata)
            stage("publicação")
        except BaseException as exc:
            if report is not None and report["terminal_rejection"]:
                # Publicação parcial: a regravação do metadata abaixo não pode apagar a decisão.
                if state is SessionState.COMPLETED:
                    state = SessionState.REJECTED
                    self.metadata["session_status"] = state.value
                self.metadata["terminal_rejection"] = report["terminal_rejection"]
                self.rejections.append(TERMINAL)
            if sealed:
                # Falha transitória do validador não é corrupção: `validate` pode repetir.
                self._note(unverified, "validator_error_at_record", exc)
            else:
                self._note(self.failures, "evidence_not_sealed", exc)
                state = SessionState.FAILED
                self.metadata["session_status"] = state.value
            report = None
        if report is not None:
            if report["terminal_rejection"] and state is SessionState.COMPLETED:
                state = SessionState.REJECTED
            return SessionOutcome(
                state, self.paths.session_dir, stop_reason, tuple(report["rejection_reasons"]))
        reasons = tuple(dict.fromkeys(
            [*self.failures, *self.interruptions, *self.rejections, *unverified]))
        verdict = SessionEligibility(eligible=False, reasons=reasons)
        if sink is not None:
            sink.publish(verdict, self.metadata)
        else:
            write_json_atomic(
                self.paths.metadata,
                {**self.metadata, "eligible_for_training": False, "rejection_reasons": list(reasons)},
            )
        return SessionOutcome(state, self.paths.session_dir, stop_reason, reasons)

    def _validate(self) -> dict:
        return validate_session(
            self.paths.session_dir, metadata=self.metadata,
            frame_source_factory=self._frame_source_factory,
        )
