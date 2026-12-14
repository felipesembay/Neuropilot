"""Validador definitivo de uma sessão (I4-D / I4-R1), fail-closed.

Não confia nas tabelas: recalcula frames (vídeo + relógios) e dataset (frames + ações) em
streaming e compara linha a linha. Três resultados independentes: aprovação técnica, estado
da revisão semântica e elegibilidade. `validate_session` não escreve; toda publicação passa
por `publish_verdict`, usada pelo recorder e pela CLI.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict, fields
import hashlib
from itertools import zip_longest
import json
import math
from pathlib import Path
import struct
from typing import Callable, Iterator

from evdev import ecodes

from neuropilot.recorder.annotations import Annotations, content_digest, load_annotations
from neuropilot.recorder.config import (
    CURRENT_SCHEMAS,
    EDIT_SCHEMA_VERSION,
    SCHEMA_VERSION,
    ClockSamplingConfig,
    SessionPaths,
    SessionState,
    ValidationConfig,
)
from neuropilot.recorder.contracts import evaluate_session_eligibility
from neuropilot.recorder.controller import ActionRecord
from neuropilot.recorder.stats import FrameTiming, NsHistogram
from neuropilot.recorder.storage import (
    ACTIONS_SCHEMA,
    DATASET_SCHEMA,
    FEEDBACK_SCHEMA,
    FRAMES_SCHEMA,
    StorageError,
    iter_clock_samples,
    iter_rows,
    write_json_atomic,
)
from neuropilot.recorder import segments as seg
from neuropilot.recorder.sync import (
    ClockMapper,
    FrameRecord,
    SyncConfig,
    SyncMetrics,
    build_frame_records,
    synchronize_stream,
)
from neuropilot.recorder.video import FrameCorrespondenceError, VideoFrameSource

LEGACY_SCHEMA = "1.3"
SEMANTIC_PENDING = "semantic_review_pending"
SEMANTIC_STALE = "semantic_review_stale"
TERMINAL = "terminal_structural_rejection"
MAX_CONTRACT_PTS_TOLERANCE_US = 10
# Cadência nominal de relógio é 1 Hz; 0,5 s de folga cobre o agendamento (teste02: 1,0009 s).
CLOCK_MAX_NOMINAL_GAP_NS = 1_500_000_000
HASHED = (
    "session.mp4", "frames.parquet", "actions.parquet", "dataset.parquet", "actions.jsonl",
    "clock_samples.jsonl", "_showinfo_frames.jsonl", "recorder.log", "feedback.parquet",
)
# feedback.parquet é fluxo isolado: sua ausência ou perda não torna a sessão inelegível.
_REQUIRED = tuple(name for name in HASHED if name != "feedback.parquet")
_NUMBER = (int, float)
_EVIDENCE_FIELDS: dict[str, tuple] = {
    "schema_version": (str,), "session_id": (str,), "session_status": (str,),
    "stop_reason": (str,), "failures": (list,), "interruptions": (list,), "rejections": (list,),
    "capture": (dict,), "controller": (dict,), "actions_written": (int,),
    "sync_consumed_fully": (bool,), "disk_min_free_gib": (int, float, type(None)),
    "force_feedback": (dict,), "validation_config": (dict,), "checksums": (dict,),
}
_CAPTURE_FIELDS = ("returncode", "stop_method", "frames_logged", "parse_errors", "failure")
_SHUTDOWN = (
    ("stop_requested", True), ("stop_confirmed", True), ("termination_status", "stopped"),
    ("producer_failures", {}), ("disconnected", False), ("disconnect_ns", None),
    ("disconnect_error", None), ("syn_dropped_count", 0), ("queue_overflow_count", 0),
    ("dropped_events_count", 0), ("dropped_snapshots_count", 0),
    ("critical_records_dropped_count", 0), ("kernel_ts_regressions", 0),
)
_LOSS_MARKERS = ("disconnect", "queue_overflow", "syn_dropped")
_AXES = ("throttle", "yaw", "pitch", "roll")
_MAX_MARKERS = 1000


class ValidationError(RuntimeError):
    """Não há sessão para validar, ou seus metadados não puderam ser lidos."""


def file_digest(path: Path) -> dict:
    digest = hashlib.sha256()
    size = 0
    with Path(path).open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
            size += len(chunk)
    return {"bytes": size, "sha256": digest.hexdigest()}


def build_checksums(session_dir: Path) -> dict:
    return {
        name: file_digest(Path(session_dir) / name)
        for name in HASHED
        if (Path(session_dir) / name).is_file()
    }


def _load_json(path: Path) -> dict | None:
    """None se ausente ou malformado. Falha de leitura não é tratada como corrupção."""
    try:
        # NaN e Infinity viram texto e reprovam na checagem de tipo.
        data = json.loads(Path(path).read_text(encoding="utf-8"), parse_constant=str)
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise ValidationError(f"Falha de leitura de {path}: {exc}") from exc
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def _legacy_evidence(report: dict | None, metadata: dict) -> dict | None:
    """Evidência de sessões 1.3 (I4-C): o relatório provisório, sem somas de verificação."""
    if not report or report.get("provisional") is not True:
        return None
    video = report.get("video") or {}
    return {
        **{key: report.get(key) for key in (
            "session_status", "stop_reason", "failures", "interruptions", "rejections",
            "controller", "actions_written", "disk_min_free_gib", "force_feedback")},
        "schema_version": metadata.get("schema_version"),
        "session_id": metadata.get("session_id"),
        "capture": video.get("capture"),
        "sync_consumed_fully": (report.get("synchronization") or {}).get("consumed_fully"),
    }


def _is_metric(value: object) -> bool:
    return type(value) in _NUMBER and math.isfinite(value) and value >= 0


def _jitter_ns(controller: dict, *, legacy: bool) -> tuple[float | None, float | None, str | None]:
    """(p95, p99, problema). None = indisponível, nunca zero.

    Sessões 1.3 só têm milissegundos arredondados: usa-se o limite superior (+0,5 µs).
    """
    shown = controller.get("snapshot_abs_jitter_ms")
    exact = controller.get("snapshot_abs_jitter_ns")
    if not isinstance(shown, dict) or (not legacy and not isinstance(exact, dict)):
        return None, None, "snapshot_jitter_evidence_missing"
    values = []
    for name in ("p95", "p99"):
        ms = shown.get(f"{name}_ms")
        if not _is_metric(ms):
            return None, None, "snapshot_jitter_evidence_invalid"
        if not isinstance(exact, dict):
            values.append(round(ms * 1e6) + 500)
            continue
        ns = exact.get(name)
        if not _is_metric(ns):
            return None, None, "snapshot_jitter_evidence_invalid"
        if abs(ms * 1e6 - ns) > 501:
            return None, None, "snapshot_jitter_evidence_contradictory"
        values.append(ns)
    return values[0], values[1], None


def quality_limits(
    t: ValidationConfig,
    *,
    timing: FrameTiming | None,
    periodic: int,
    span_ns: int,
    jitter_p95_ns: float | None,
    jitter_p99_ns: float | None,
    missed: int | None,
    recorded_periodic: int | None,
    latency: NsHistogram | None,
    invalid: int,
    total: int,
) -> list[str]:
    """Critérios de qualidade sobre valores em unidades originais (ns e contagens)."""
    reasons: list[str] = []

    def ns(milliseconds: float) -> int:
        return round(milliseconds * 1_000_000)

    if timing is not None:
        span = (timing.last_ns - timing.first_ns) if timing.count > 1 else 0
        if span <= 0 or (timing.count - 1) * 1_000_000_000 < t.min_effective_fps * span:
            reasons.append("effective_fps_below_minimum")
        _p50, p95, p99 = timing.intervals.quantiles(0.50, 0.95, 0.99)
        if p95 is None or p95 > ns(t.max_interval_p95_ms):
            reasons.append("frame_interval_p95_exceeded")
        if p99 is None or p99 > ns(t.max_interval_p99_ms):
            reasons.append("frame_interval_p99_exceeded")
        if timing.intervals.max is not None and timing.intervals.max > ns(t.max_frame_gap_ms):
            reasons.append("frame_gap_exceeded")
        if timing.regressions:
            reasons.append("frame_timestamp_regression")
        if timing.zero_intervals:
            reasons.append("zero_frame_interval")
        if timing.min_window_frames is None:
            reasons.append("local_cadence_unavailable")
        elif timing.min_window_frames * 1_000_000_000 < t.min_window_fps * timing.window_ns:
            reasons.append("local_fps_below_minimum")
    if periodic < 2 or span_ns <= 0 or (periodic - 1) * 1_000_000_000 < t.min_snapshot_hz * span_ns:
        reasons.append("snapshot_frequency_below_minimum")
    for name, value, maximum in (
        ("snapshot_jitter_p95", jitter_p95_ns, t.max_jitter_p95_ms),
        ("snapshot_jitter_p99", jitter_p99_ns, t.max_jitter_p99_ms),
    ):
        if value is None:
            reasons.append(f"{name}_unavailable")
        elif not value <= ns(maximum):
            reasons.append(f"{name}_exceeded")
    if missed is None or recorded_periodic is None or (
        missed * 100 > t.max_missed_deadlines_pct * (recorded_periodic + missed)
    ):
        reasons.append("missed_deadlines_exceeded")
    if latency is None or not latency.count:
        reasons.append("event_latency_unavailable")
    else:
        _p50, p95, p99 = latency.quantiles(0.50, 0.95, 0.99)
        if p95 > ns(t.max_latency_p95_ms):
            reasons.append("event_latency_p95_exceeded")
        if p99 > ns(t.max_latency_p99_ms):
            reasons.append("event_latency_p99_exceeded")
    if total and invalid > t.max_invalid_ratio * total:
        reasons.append("invalid_frame_ratio_exceeded")
    return reasons


def _f32(value: float | None) -> float | None:
    return None if value is None else struct.unpack("f", struct.pack("f", value))[0]


def _actions(paths: SessionPaths) -> Iterator[ActionRecord]:
    return (ActionRecord(**row) for row in iter_rows(paths.actions, ACTIONS_SCHEMA))


def _frames(paths: SessionPaths) -> Iterator[FrameRecord]:
    return (FrameRecord(**row) for row in iter_rows(paths.frames, FRAMES_SCHEMA))


def _is_content_error(exc: Exception, session_dir: Path) -> bool:
    """Conteúdo comprovadamente inválido; o resto (E/S, memória, processo) é falha de execução."""
    if isinstance(exc, StorageError):  # leitura de artefato: ausente é fato, erro de E/S não
        return isinstance(exc.__cause__, FileNotFoundError) or not isinstance(exc.__cause__, OSError)
    if isinstance(exc, FileNotFoundError):  # só arquivo da sessão; executável ausente não é
        return str(exc.filename or "").startswith(str(session_dir))
    return isinstance(
        exc, (FrameCorrespondenceError, ValueError, KeyError, TypeError, AssertionError))


class _Validation:
    def __init__(self, session_dir: Path, metadata: dict | None, frame_source_factory: Callable) -> None:
        self.paths = SessionPaths(Path(session_dir))
        self.frame_source_factory = frame_source_factory
        self.structural: list[str] = []
        self.quality: list[str] = []
        self.execution: list[str] = []
        stored = _load_json(self.paths.metadata)
        previous = _load_json(self.paths.quality_report)
        self.metadata = metadata if metadata is not None else stored
        meta_schema = (self.metadata or {}).get("schema_version")
        evidence = _load_json(self.paths.capture_evidence)
        self.legacy_report = False
        if (evidence is None and meta_schema == LEGACY_SCHEMA
                and not self.paths.capture_evidence.exists()):
            evidence = _legacy_evidence(previous, self.metadata)
            self.legacy_report = evidence is not None
        if self.metadata is None and evidence is None:
            raise ValidationError(f"Sem metadata.json nem evidência legível em {session_dir}")
        if self.metadata is None:
            self.fail("metadata_missing_or_unreadable")
            self.metadata = {}
        if evidence is None:
            self.fail("capture_evidence_missing_or_unreadable")
            evidence = {}
        self.evidence = evidence
        # Só sessões 1.4 recebem escrita; legadas e versões desconhecidas ficam intactas.
        self.writable = SCHEMA_VERSION in (meta_schema, evidence.get("schema_version"))
        # Sessão editada: a evidência continua sendo o registro da gravação original e as
        # contagens e somas vêm do manifesto.
        self.edited = meta_schema == EDIT_SCHEMA_VERSION or self.paths.edit_manifest.exists()
        self.edit: dict | None = None
        self.segment_timing: list[FrameTiming] = []
        self.segment_control: list[tuple[int, int, NsHistogram]] = []
        self.terminal_before = self.read_terminal(stored, previous)
        self.session_id = self.metadata.get("session_id") or evidence.get("session_id") or ""
        controller = evidence.get("controller")
        self.controller = controller if isinstance(controller, dict) else {}
        self.thresholds: ValidationConfig | None = None
        self.timing: FrameTiming | None = None
        self.metrics = SyncMetrics()
        self.clock = None
        self.consumed = False
        self.sample_valid = bytearray()
        self.frames_total = self.valid = self.excluded = self.pending = self.candidates = 0
        self.first_ns: int | None = None
        self.last_ns: int | None = None
        self.control: dict = {}
        self.periodic = self.span_ns = 0
        self.latency: NsHistogram | None = None
        self.delta = NsHistogram()
        self.restarts: list[dict] = []
        self.restarts_total = 0
        self.artifacts: dict = {}
        self.intervals: list[dict] = []
        self.digest: str | None = None
        self.feedback: dict | None = None
        self.max_pts_error_ns: int | None = None

    def read_terminal(self, stored: dict | None, previous: dict | None) -> list[str]:
        """Rejeição já publicada em qualquer dos três destinos; nunca é desfeita."""
        found: list[str] = []
        records = [(stored or {}).get("terminal_rejection"),
                   (previous or {}).get("terminal_rejection")]
        if self.paths.rejection.exists():
            records.append(_load_json(self.paths.rejection) or {"reasons": ["marker_unreadable"]})
        for record in records:
            if record is None:
                continue
            reasons = record.get("reasons") if isinstance(record, dict) else None
            for reason in reasons if isinstance(reasons, list) and reasons else ["marker_malformed"]:
                if str(reason) not in found:
                    found.append(str(reason))
        return found

    def fail(self, reason: str) -> None:
        if reason not in self.structural:
            self.structural.append(reason)

    def limit(self, reason: str) -> None:
        if reason not in self.quality:
            self.quality.append(reason)

    def step(self, name: str, action: Callable[[], None]) -> None:
        try:
            action()
        except Exception as exc:
            detail = f"{type(exc).__name__}: {exc}"
            if _is_content_error(exc, self.paths.session_dir):
                self.fail(f"{name}_check_failed: {detail}")
            else:
                self.execution.append(f"validator_error: {name}: {detail}")

    # ------------------------------------------------------------ estrutura

    def check_edit(self) -> None:
        self.edit = seg.load(self.paths)
        if self.edit is None or self.edit.get("session_id") != self.session_id or (
                self.metadata.get("schema_version") != EDIT_SCHEMA_VERSION):
            self.edit = None
            self.fail("edit_manifest_missing_or_inconsistent")
            return
        original = self.edit["original"]
        if (original.get("session_id") != self.session_id
                or original["frames"] != self.evidence["capture"]["frames_logged"]
                or original["actions"] != self.evidence["actions_written"]
                or original["checksums"] != self.evidence["checksums"]):
            self.fail("edit_original_evidence_mismatch")
        approval = self.edit["semantic_approval"]
        checksums = self.edit["checksums"]
        if (approval["artifacts_sha256"].get("session.mp4") != (checksums.get("session.mp4") or {}).get("sha256")
                or approval["artifacts_sha256"].get("frames.parquet") != (checksums.get("frames.parquet") or {}).get("sha256")):
            self.fail("edit_semantic_approval_mismatch")

    def expected(self, key: str, original: object) -> object:
        return original if self.edit is None else self.edit["counts"].get(key)

    def check_artifacts(self) -> None:
        recorded = self.evidence.get("checksums") if self.edit is None else self.edit["checksums"]
        if not self.legacy_report and not isinstance(recorded, dict):
            self.fail("checksums_missing")
        recorded = recorded if isinstance(recorded, dict) else {}
        for name in HASHED:
            path = self.paths.session_dir / name
            isolated = name == "feedback.parquet"
            if not path.is_file():
                if not isolated and (name in _REQUIRED and not (
                        self.legacy_report and name == "recorder.log")):
                    self.fail(f"artifact_missing: {name}")
                continue
            try:
                found = file_digest(path)
            except OSError:
                if not isolated:
                    raise
                self.artifacts[name] = {"checksum": "unreadable"}
                continue
            expected = recorded.get(name)
            status = "unavailable" if expected is None else "match" if expected == found else "mismatch"
            if status == "mismatch" and not isolated:
                self.fail(f"checksum_mismatch: {name}")
            if not self.legacy_report and expected is None and not isolated:
                self.fail(f"checksum_missing: {name}")
            self.artifacts[name] = {**found, "checksum": status}

    def check_metadata(self) -> None:
        meta, evidence = self.metadata, self.evidence
        versions = (meta.get("schema_version"), evidence.get("schema_version"))
        if self.edit is not None:
            versions = (meta.get("schema_version"), evidence.get("schema_version"))
            if versions != (EDIT_SCHEMA_VERSION, SCHEMA_VERSION):
                self.fail(f"edited_schema_mismatch: {versions!r}")
            versions = ()
        for version in versions:
            if version not in (SCHEMA_VERSION, LEGACY_SCHEMA):
                self.fail(f"schema_version_unsupported: {version!r}")
        status = evidence.get("session_status")
        for key in ("session_id", "schema_version", "session_status"):
            published_rejection = (
                key == "session_status" and self.terminal_before and meta.get(key) == "rejected")
            if key == "schema_version" and self.edit is not None:
                continue
            if meta.get(key) != evidence.get(key) and not published_rejection:
                self.fail(f"metadata_evidence_mismatch: {key}")
        for key in ("target_fps", "video_config", "clock", "calibration", "resolution"):
            if not meta.get(key):
                self.fail(f"metadata_field_missing: {key}")
        if status != "completed":
            self.fail(f"session_not_completed: {status}")
        if self.legacy_report:
            for key in ("failures", "interruptions", "rejections"):
                if not isinstance(evidence.get(key), list):
                    self.fail(f"evidence_missing: {key}")
            return
        for key, types in _EVIDENCE_FIELDS.items():
            if key not in evidence or type(evidence[key]) not in types:
                self.fail(f"evidence_missing_or_invalid: {key}")
        capture = evidence.get("capture")
        for key in _CAPTURE_FIELDS:
            if not isinstance(capture, dict) or key not in capture:
                self.fail(f"evidence_missing_or_invalid: capture.{key}")

    def check_shutdown(self) -> None:
        stats = self.controller
        for key, expected in _SHUTDOWN:
            if key not in stats or type(stats[key]) is not type(expected) or stats[key] != expected:
                self.fail(f"controller_evidence: {key}={stats.get(key)!r}")
        if not stats.get("disconnected") and stats.get("disconnect_ns") is not None:
            self.fail("disconnect_evidence_contradictory")
        for key in ("native_events_count", "snapshots_count", "periodic_snapshots_count",
                    "missed_deadlines_count"):
            if type(stats.get(key)) is not int or stats[key] < 0:
                self.fail(f"controller_evidence: {key}={stats.get(key)!r}")
        capture = self.evidence.get("capture")
        if not (
            isinstance(capture, dict) and capture.get("returncode") == 0
            and capture.get("parse_errors") == 0 and capture.get("failure") is None
            and capture.get("stop_method") == "q"
        ):
            self.fail("video_capture_not_cleanly_finished")
        if self.evidence.get("sync_consumed_fully") is not True:
            self.fail("recorder_sync_not_fully_consumed")

    # ------------------------------------------------------------ conteúdo

    def check_frames(self) -> None:
        video = self.metadata.get("video_config") or {}
        target = self.metadata.get("target_fps") or video.get("target_fps")
        window_s = self.thresholds.local_window_s if self.thresholds else 1.0
        self.timing = FrameTiming(target, int(window_s * 1e9))
        previous = None
        starts = [] if self.edit is None else [s["first"] for s in self.edit["segments"]]
        for index, frame in enumerate(_frames(self.paths)):
            if index in starts:
                self.segment_timing.append(FrameTiming(target, int(window_s * 1e9)))
            if self.segment_timing:
                self.segment_timing[-1].add(frame)
            if frame.frame_id != index or frame.session_id != self.session_id:
                self.fail("frames_identifiers_inconsistent")
            if previous is not None and frame.capture_ns <= previous:
                self.limit("capture_timestamp_not_increasing")
            previous = frame.capture_ns
            self.first_ns = frame.capture_ns if self.first_ns is None else self.first_ns
            self.last_ns = frame.capture_ns if self.last_ns is None else max(self.last_ns, frame.capture_ns)
            self.timing.add(frame)
            self.frames_total += 1
        if not self.frames_total:
            self.fail("no_frames")
        logged = self.expected("frames", (self.evidence.get("capture") or {}).get("frames_logged"))
        if logged != self.frames_total:
            self.fail(f"frame_count_mismatch: captured={logged} frames={self.frames_total}")

    def check_clock(self) -> None:
        """A série precisa cercar a captura; extrapolação não substitui cobertura."""
        count = 0
        first = previous = None
        for sample in iter_clock_samples(self.paths.clock_samples):
            count += 1
            if previous is not None:
                gap = sample.mono_mid_ns - previous
                if gap <= 0:
                    self.fail("clock_series_not_monotonic")
                elif gap > CLOCK_MAX_NOMINAL_GAP_NS:
                    self.fail("clock_cadence_gap_exceeded")
            previous = sample.mono_mid_ns
            first = previous if first is None else first
        if count < 2:
            self.fail("clock_series_insufficient")
        if first is None or self.first_ns is None or first > self.first_ns:
            self.fail("clock_coverage_start_missing")
        if previous is None or self.last_ns is None or previous < self.last_ns:
            self.fail("clock_coverage_end_missing")

    def check_video(self) -> None:
        """Vídeo decodificado + showinfo + relógios devem reproduzir frames.parquet."""
        clock = self.metadata["clock"]
        config = ClockSamplingConfig(**{f.name: clock[f.name] for f in fields(ClockSamplingConfig)})
        mapper = ClockMapper.from_config(iter_clock_samples(self.paths.clock_samples), config)
        self.clock = mapper.summary
        if not self.clock.reliable or self.clock.sample_gap_exceeded:
            self.limit(f"clock_unreliable: {self.clock.reason or 'sample_gap_exceeded'}")
        tolerance = min(
            self.metadata["video_config"]["max_pts_match_error_us"], MAX_CONTRACT_PTS_TOLERANCE_US
        )
        source = self.frame_source_factory(self.session_id, tolerance_us=tolerance)
        if self.edit is None:
            rebuilt = build_frame_records(
                source.iter_raw_frames(self.paths), clock_mapper=mapper,
                max_frame_gap_ns=SyncConfig().max_frame_gap_ns,
            )
        else:
            rebuilt = (record for part in seg.frame_records(seg.raw_frames(
                self.paths, self.session_id, self.edit["segments"], tolerance_us=tolerance),
                mapper) for record in part)
        for index, (expected, stored) in enumerate(zip_longest(rebuilt, _frames(self.paths))):
            if expected != stored:
                self.fail(f"video_frames_mismatch: frame {index}")
                break
        self.max_pts_error_ns = getattr(source, "max_pts_error_ns", None)

    def check_actions(self) -> None:
        seen = bytearray()
        count = duplicated = 0
        kinds = {"event": 0, "snapshot": 0}
        intervals, latency = NsHistogram(), NsHistogram()
        first_snapshot = last_snapshot = None
        periodic = 0
        restart_code = self.thresholds.restart_button_code if self.thresholds else ecodes.BTN_WEST
        for record in _actions(self.paths):
            count += 1
            index = record.action_id
            if record.session_id != self.session_id:
                self.fail("actions_session_id_mismatch")
            if record.record_subtype in _LOSS_MARKERS:
                self.fail(f"actions_contain_{record.record_subtype}")
            if self.edit is not None:
                # action_id original: único e crescente, com lacunas onde houve corte.
                if index >= 50_000_000 or index <= getattr(self, "_last_action", -1):
                    self.fail("action_id_not_increasing")
                self._last_action = index
            elif not 0 <= index < 50_000_000:
                self.fail("action_id_out_of_range")
            else:
                if index >= len(seen):
                    seen.extend(bytes(index + 1 - len(seen) + 4096))
                duplicated += seen[index]
                seen[index] = 1
            kinds[record.record_type] = kinds.get(record.record_type, 0) + 1
            if record.state_valid:
                values = [getattr(record, axis) for axis in _AXES]
                if any(v is None for v in values) or not (
                    0.0 <= values[0] <= 1.0 and all(-1.0 <= v <= 1.0 for v in values[1:])
                ):
                    self.fail("actions_axis_out_of_range")
            if record.record_subtype == "periodic_snapshot":
                periodic += 1
                if last_snapshot is not None:
                    intervals.add(record.timestamp_ns - last_snapshot)
                first_snapshot = record.timestamp_ns if first_snapshot is None else first_snapshot
                last_snapshot = record.timestamp_ns
            if record.record_type == "event" and record.kernel_timestamp_ns is not None:
                latency.add(record.received_ns - record.kernel_timestamp_ns)
                if (record.event_type, record.event_code, record.event_value) == (
                    ecodes.EV_KEY, restart_code, 1
                ):
                    self.restarts_total += 1
                    if len(self.restarts) < _MAX_MARKERS:
                        self.restarts.append({
                            "action_id": index, "timestamp_ns": record.kernel_timestamp_ns,
                            "status": "candidate",
                        })
        if not count:
            self.fail("no_actions")
        elif self.edit is None and (
                duplicated or seen.count(1) != count or seen[:count].count(1) != count):
            self.fail("action_id_not_contiguous")
        for name, found, expected in (
            ("actions_written", count, self.expected("actions", self.evidence.get("actions_written"))),
            ("native_events", kinds["event"],
             self.expected("native_events", self.controller.get("native_events_count"))),
            ("snapshots", kinds["snapshot"],
             self.expected("snapshots", self.controller.get("snapshots_count"))),
            ("periodic_snapshots", periodic,
             self.expected("periodic_snapshots", self.controller.get("periodic_snapshots_count"))),
        ):
            if found != expected:
                self.fail(f"action_count_mismatch: {name} artifacts={found} evidence={expected}")
        self.periodic = periodic
        self.span_ns = (last_snapshot - first_snapshot) if periodic > 1 else 0
        self.latency = latency
        self.control = {
            "records": count,
            "events": kinds["event"],
            "snapshots": kinds["snapshot"],
            "effective_snapshot_hz_from_artifacts":
                (periodic - 1) * 1e9 / self.span_ns if self.span_ns > 0 else None,
            "snapshot_interval_ms": intervals.summary_ms(),
            "event_receive_latency_ms": latency.summary_ms(),
        }

        if self.edit is not None:
            self.check_segment_actions()

    def check_segment_actions(self) -> None:
        """Toda linha pertence a um segmento ou é contexto declarado; medidas por segmento."""
        actions = list(_actions(self.paths))
        covered: set[int] = set()
        intervals = NsHistogram()
        periodic_total = span_total = 0
        for context, body in seg.split_actions(actions, self.edit["segments"]):
            covered.update(a.action_id for a in (*context, *body))
            times = [a.timestamp_ns for a in body if a.record_subtype == "periodic_snapshot"]
            for before, after in zip(times, times[1:]):
                intervals.add(after - before)
            span = times[-1] - times[0] if len(times) > 1 else 0
            self.segment_control.append((len(times), span))
            periodic_total += len(times)
            span_total += span
        if len(covered) != len(actions):
            self.fail("actions_outside_segments")
        self.control["snapshot_interval_ms"] = intervals.summary_ms()
        self.control["effective_snapshot_hz_from_artifacts"] = (
            (periodic_total - len(self.segment_control)) * 1e9 / span_total if span_total > 0 else None)

    def check_journal(self) -> None:
        names = set(ACTIONS_SCHEMA.names)
        with self.paths.actions_journal.open(encoding="utf-8") as journal:
            pairs = zip_longest(journal, iter_rows(self.paths.actions, ACTIONS_SCHEMA))
            for number, (line, row) in enumerate(pairs, 1):
                data = None if line is None else json.loads(line)
                if data is None or row is None or set(data) != names:
                    self.fail(f"journal_parquet_mismatch: linha {number}")
                    return
                for axis in _AXES:
                    data[axis] = _f32(data[axis])
                if data != row:
                    self.fail(f"journal_parquet_mismatch: linha {number}")
                    return

    def check_feedback(self) -> None:
        """Fluxo isolado: contradição marca `compromised`, sem reprovar a sessão."""
        declared = self.evidence.get("force_feedback")
        declared = declared if isinstance(declared, dict) else {}
        status = declared.get("status")
        observed = declared.get("events_observed")
        if self.edit is not None and status in ("captured_events", "available_no_events"):
            observed = self.edit["counts"].get("feedback")
            status = "captured_events" if observed else "available_no_events"
            declared = {**declared, "status": status, "events_observed": observed}
        artifact = self.artifacts.get("feedback.parquet", {})
        recorded = self.evidence.get("checksums") if self.edit is None else self.edit["checksums"]
        problems: list[str] = []
        rows = None
        if status not in ("unavailable", "available_no_events", "captured_events", "compromised"):
            problems.append(f"status de evidência inválido: {status!r}")
        if not self.paths.feedback.is_file():
            if status != "unavailable" or (isinstance(recorded, dict) and "feedback.parquet" in recorded):
                problems.append("arquivo esperado ausente")
        else:
            if artifact.get("checksum") not in ("match",) and not (
                    self.legacy_report and artifact.get("checksum") == "unavailable"):
                problems.append(f"hash {artifact.get('checksum')}")
            try:
                count = 0
                for row in iter_rows(self.paths.feedback, FEEDBACK_SCHEMA):
                    if row["session_id"] != self.session_id or row["feedback_id"] != count:
                        problems.append("identificadores inconsistentes")
                        break
                    count += 1
                else:
                    rows = count
            except Exception as exc:
                problems.append(f"leitura ou schema: {exc}")
            if rows is not None and status != "compromised" and rows != (observed or 0):
                problems.append(f"contagem divergente: arquivo={rows} declarado={observed}")
        if problems:
            self.feedback = {
                **declared, "status": "compromised",
                "failures": [*(declared.get("failures") or []), *problems],
                "events_declared": observed, "events_observed": None, "events_verified": None,
            }
        else:
            self.feedback = {**declared, "events_verified": rows}

    def check_dataset(self, annotations: Callable[[], Annotations]) -> None:
        """Ressincroniza a partir dos brutos e compara com dataset.parquet."""
        notes = annotations()
        hits = [dict(asdict(item), frames=0, first_frame_id=None, last_frame_id=None)
                for item in notes.exclusions]
        samples = (synchronize_stream(
            _frames(self.paths), _actions(self.paths),
            disconnect_ns=self.controller.get("disconnect_ns"), metrics=self.metrics,
        ) if self.edit is None else self.segment_samples())
        rows = 0
        mismatch = False
        for sample, row in zip_longest(samples, iter_rows(self.paths.dataset, DATASET_SCHEMA)):
            if sample is not None and row is not None:
                expected = asdict(sample)
                for axis in _AXES:
                    expected[axis] = _f32(expected[axis])
                mismatch = mismatch or expected != row
            else:
                mismatch = True
            if row is None:
                continue
            rows += 1
            targets = [row[axis] for axis in _AXES]
            self.sample_valid.append(bool(row["valid"]))
            if row["valid"]:
                if any(v is None for v in targets) or row["delta_ns"] is None:
                    self.fail("dataset_valid_row_without_target")
                elif row["delta_ns"] > 0:
                    self.fail("positive_delta_ns")
                else:
                    self.delta.add(row["delta_ns"])
                self.valid += 1
            elif any(v is not None for v in targets):
                self.fail("dataset_invalid_row_with_target")
            status = None
            for hit, item in zip(hits, notes.exclusions):
                if item.status != "rejected" and item.contains(row["capture_ns"]):
                    status = item.status
                    hit["frames"] += 1
                    hit["first_frame_id"] = (
                        row["frame_id"] if hit["first_frame_id"] is None else hit["first_frame_id"])
                    hit["last_frame_id"] = row["frame_id"]
                    break
            self.excluded += status == "confirmed"
            self.pending += status == "candidate"
            self.candidates += bool(row["valid"]) and status != "confirmed"
        self.consumed = True
        self.intervals = hits
        if mismatch:
            self.fail("dataset_resynchronization_mismatch")
        if rows != self.frames_total:
            self.fail(f"dataset_row_count_mismatch: {rows} != {self.frames_total}")

    def segment_samples(self) -> Iterator:
        """Ressincroniza cada segmento só com o seu corpo e o seu contexto."""
        frames = list(_frames(self.paths))
        origin = next((f.capture_ns for f in frames if f.valid), 0)
        parts = seg.split_actions(list(_actions(self.paths)), self.edit["segments"])
        for segment, (context, body) in zip(self.edit["segments"], parts):
            part = frames[segment["first"]:segment["first"] + segment["count"]]
            yield from seg.samples(part, seg.stream(context, body), origin, self.metrics)

    # ------------------------------------------------------------ critérios

    def check_limits(self) -> None:
        if self.thresholds is None:
            self.limit("limits_not_evaluated")
            return
        if self.metadata.get("target_fps") != self.thresholds.target_fps:
            self.limit("cadence_limits_not_defined_for_target_fps")
        p95, p99, problem = _jitter_ns(self.controller, legacy=self.legacy_report)
        if problem:
            self.fail(problem)
        missed, recorded = (self.controller.get(key) for key in
                            ("missed_deadlines_count", "periodic_snapshots_count"))
        # Os mesmos limites; em sessão editada, a cadência vale por segmento contínuo.
        # A latência kernel→recorder continua medida na sessão inteira, como no original:
        # um segmento sem comandos do operador não tem o que medir.
        parts = [(self.timing, self.periodic, self.span_ns, self.latency,
                  self.frames_total - self.valid if self.consumed else 0, self.frames_total)]
        if self.edit is not None:
            parts = []
            for segment, timing, (periodic, span) in zip(
                    self.edit["segments"], self.segment_timing, self.segment_control, strict=True):
                rows = self.sample_valid[segment["first"]:segment["first"] + segment["count"]]
                parts.append((timing, periodic, span, self.latency, rows.count(0), segment["count"]))
        for timing, periodic, span, latency, invalid, total in parts:
            for reason in quality_limits(
                self.thresholds, timing=timing, periodic=periodic, span_ns=span,
                jitter_p95_ns=p95, jitter_p99_ns=p99,
                missed=missed if type(missed) is int else None,
                recorded_periodic=recorded if type(recorded) is int else None,
                latency=latency, invalid=invalid, total=total,
            ):
                self.limit(reason)

    def load_thresholds(self) -> None:
        """Os limites da captura, completos; nenhum campo é preenchido por padrão."""
        if self.legacy_report:
            self.thresholds = ValidationConfig()  # 1.3 não os registrava; nunca elegível
            return
        stored = self.evidence.get("validation_config")
        names = {f.name for f in fields(ValidationConfig)}
        if not isinstance(stored, dict) or set(stored) != names:
            self.fail("validation_config_missing_or_incomplete")
            return
        try:
            self.thresholds = ValidationConfig(**stored)
        except (TypeError, ValueError) as exc:
            self.fail(f"validation_config_invalid: {exc}")

    def run(self, annotations_path: Path | None) -> dict:
        self.load_thresholds()
        notes = [Annotations()]

        def annotations() -> Annotations:
            fps = self.metadata.get("target_fps")
            end = None if self.last_ns is None or not fps else self.last_ns + 1_000_000_000 // fps
            notes[0] = load_annotations(
                annotations_path or self.paths.annotations, self.session_id,
                session_start_ns=self.first_ns, session_end_ns=end,
            )
            return notes[0]

        if self.edited:
            self.step("edit", self.check_edit)
        self.step("artifacts", self.check_artifacts)
        self.step("metadata", self.check_metadata)
        self.step("shutdown", self.check_shutdown)
        self.step("frames", self.check_frames)
        self.step("clock", self.check_clock)
        self.step("video", self.check_video)
        self.step("actions", self.check_actions)
        self.step("journal", self.check_journal)
        self.step("feedback", self.check_feedback)
        self.step("dataset", lambda: self.check_dataset(annotations))
        eligibility = evaluate_session_eligibility(
            sync_metrics=self.metrics, stream_consumed_fully=self.consumed,
            capture_integrity=self.controller.get("integrity"),
        )
        for reason in eligibility.reasons:
            self.fail(reason)
        self.step("limits", self.check_limits)
        identity = {
            name: self.artifacts.get(name, {}).get("sha256")
            for name in ("session.mp4", "frames.parquet")
        }
        if self.edit is not None:
            identity["edit_manifest.json"] = file_digest(self.paths.edit_manifest)["sha256"]
        if all(identity.values()):
            self.digest = content_digest(self.session_id, notes[0].exclusions, identity)
        return self.report(notes[0])

    # ------------------------------------------------------------ relatório

    def terminal_reasons(self) -> list[str]:
        """Rejeições estruturais confirmadas, somadas às já publicadas."""
        confirmed = [r for r in self.structural if not r.startswith("session_not_completed")]
        if self.execution:  # só o que foi comparado diretamente nos arquivos é confirmado
            confirmed = [r for r in confirmed if r.startswith(
                ("artifact_missing", "checksum_mismatch", "checksum_missing"))]
        return list(dict.fromkeys([*self.terminal_before, *confirmed]))

    def report(self, notes: Annotations) -> dict:
        evidence_reasons = [
            str(reason) for key in ("failures", "interruptions", "rejections")
            for reason in (self.evidence.get(key) or [])
        ]
        terminal = self.terminal_reasons()
        status = self.evidence.get("session_status")
        if terminal and status == SessionState.COMPLETED.value:
            status = SessionState.REJECTED.value
        technical = list(dict.fromkeys([
            *evidence_reasons, *([TERMINAL, *self.terminal_before] if self.terminal_before else []),
            *self.structural, *self.quality, *self.execution,
        ]))
        semantic: list[str] = []
        if notes.errors:
            review = "invalid_annotations"
            semantic.append("annotations_invalid")
        else:
            review = notes.review_status
            if review == "approved" and (self.digest is None or notes.approved_digest != self.digest):
                review = "pending"
                semantic.append(SEMANTIC_STALE)
            if review == "approved" and any(i.status == "candidate" for i in notes.exclusions):
                review = "pending"
                semantic.append("candidate_intervals_unresolved")
            if review != "approved":
                semantic.append(SEMANTIC_PENDING)
            if self.consumed and not self.candidates:
                semantic.append("no_training_frames")
        if self.legacy_report:
            semantic.append("legacy_session_without_checksums")
        elif LEGACY_SCHEMA in (self.metadata.get("schema_version"), self.evidence.get("schema_version")):
            semantic.append("legacy_schema_ineligible")
        reasons = list(dict.fromkeys([*technical, *semantic]))
        timing = self.timing.summary() if self.timing else None
        metrics = self.metrics.summary_dict(clock_summary=self.clock)
        metrics["delta_ns_ms"] = self.delta.summary_ms()
        known = self.consumed and not notes.errors
        duration_s = None
        if self.first_ns is not None and self.last_ns is not None:
            duration_s = (self.last_ns - self.first_ns) / 1e9
            if self.edit is not None:
                duration_s = sum(t.last_ns - t.first_ns for t in self.segment_timing) / 1e9
        # Derivados ficam de fora para que revalidar reproduza o mesmo relatório.
        derived = {self.paths.quality_report.name, self.paths.metadata.name,
                   self.paths.annotations.name, self.paths.rejection.name}
        total_bytes = sum(
            p.stat().st_size for p in self.paths.session_dir.iterdir()
            if p.is_file() and p.name not in derived)
        restarts = [
            {**item, "elapsed_s": None if self.first_ns is None
             else round((item["timestamp_ns"] - self.first_ns) / 1e9, 3)}
            for item in self.restarts
        ]
        unavailable = ["latência física controle→imagem", "carga de GPU/NVENC/CPU", "visibilidade do conteúdo"]
        if self.legacy_report:
            unavailable.append("somas de verificação gravadas no encerramento")
        return {
            "schema_version": EDIT_SCHEMA_VERSION if self.edit is not None else SCHEMA_VERSION,
            **({} if self.edit is None else {"edit": {
                "segments": len(self.edit["segments"]), "counts": self.edit["counts"],
                "original_frames": self.edit["original"]["frames"],
                "original_technical_status": self.edit["original"]["technical_verdict"]["technical_status"],
                "original_rejection_reasons": self.edit["original"]["technical_verdict"]["rejection_reasons"],
                "reencodes": self.edit["reencodes"],
                "operations": self.edit["operations"]}}),
            "provisional": False,
            "session_id": self.session_id,
            "session_status": status,
            "stop_reason": self.evidence.get("stop_reason"),
            "technical_status": "rejected" if technical else "approved",
            "semantic_review": review,
            "eligible_for_training": not reasons,
            "rejection_reasons": reasons,
            "technical_reasons": technical,
            "structural_reasons": list(self.structural),
            "quality_reasons": list(self.quality),
            "execution_errors": list(self.execution),
            "terminal_rejection": {"reasons": terminal} if terminal else None,
            "session_writable": self.writable,
            "failures": self.evidence.get("failures"),
            "interruptions": self.evidence.get("interruptions"),
            "rejections": self.evidence.get("rejections"),
            "duration_s": duration_s,
            "video": {
                "capture": self.evidence.get("capture"),
                "max_pts_error_ns": self.max_pts_error_ns,
                "max_conversion_uncertainty_ns": self.timing.max_uncertainty_ns if self.timing else None,
                **(timing or {}),
            },
            "frames": {
                "total": self.frames_total,
                "temporally_valid": self.valid if self.consumed else None,
                "temporally_invalid": self.frames_total - self.valid if self.consumed else None,
                "semantically_excluded": self.excluded if known else None,
                "in_candidate_intervals": self.pending if known else None,
                "training_candidates": self.candidates if known else None,
            },
            "semantic": {
                "annotations_present": notes.present,
                "errors": list(notes.errors),
                "content_digest": self.digest,
                "approved_digest": notes.approved_digest,
                "intervals": self.intervals,
                "restart_markers": restarts,
                "restart_markers_total": self.restarts_total,
            },
            "controller": {**self.control, "recorder_evidence": self.controller or None},
            "synchronization": {"consumed_fully": self.consumed, **metrics},
            "force_feedback": self.feedback,
            "integrity": {
                "evidence_source":
                    "legacy_provisional_report" if self.legacy_report else "capture_evidence",
                "artifacts": self.artifacts,
            },
            "storage": {
                "session_bytes": total_bytes,
                "mb_per_min": round(total_bytes / 1e6 / (duration_s / 60), 1) if duration_s else None,
                "disk_min_free_gib": self.evidence.get("disk_min_free_gib"),
            },
            "shutdown": {
                "producers_stopped": self.controller.get("stop_confirmed"),
                "termination_status": self.controller.get("termination_status"),
                "video_stop_method": (self.evidence.get("capture") or {}).get("stop_method"),
            },
            "thresholds": None if self.thresholds is None else asdict(self.thresholds),
            "measurement": {
                "estimated": [
                    "percentis por histograma (nunca abaixo do exato; resolução 1 µs até 100 ms)",
                    "incerteza da conversão de relógios", "MB/min a partir da duração dos frames",
                ],
                "unavailable": unavailable,
            },
        }


def validate_session(
    session_dir: Path,
    *,
    metadata: dict | None = None,
    annotations_path: Path | None = None,
    frame_source_factory: Callable = VideoFrameSource,
) -> dict:
    """Relatório definitivo. Não escreve nada."""
    if not Path(session_dir).is_dir():
        raise ValidationError(f"Sessão inexistente: {session_dir}")
    return _Validation(session_dir, metadata, frame_source_factory).run(annotations_path)


def publish_verdict(
    session_dir: Path, report: dict, *, metadata: dict | None = None, update_report: bool = True
) -> None:
    """Único ponto que grava uma decisão na sessão (recorder e CLI).

    Rejeição estrutural é sempre persistida por inteiro, mesmo com `update_report=False` (saída
    externa): marcador primeiro, e a falha de um destino não impede os demais. Sem ela, toda
    redução de elegibilidade grava o metadata.json primeiro; a promoção grava-o por último.
    Sessões legadas ou de versão desconhecida não são tocadas.
    """
    if not report["session_writable"]:
        return
    paths = SessionPaths(Path(session_dir))
    terminal = report["terminal_rejection"]
    demotes = terminal is not None or report["technical_status"] != "approved"
    if not (update_report or demotes):
        return
    errors: list[Exception] = []

    def attempt(action: Callable[[], None]) -> None:
        try:
            action()
        except Exception as exc:
            if terminal is None:
                raise
            errors.append(exc)

    def publish_metadata() -> None:
        current = _load_json(paths.metadata) if metadata is None else metadata
        if current is None:
            return
        published = {
            **current,
            "eligible_for_training": report["eligible_for_training"],
            "rejection_reasons": report["rejection_reasons"],
        }
        if terminal is not None:
            published["terminal_rejection"] = terminal
            if published.get("session_status") == SessionState.COMPLETED.value:
                published["session_status"] = SessionState.REJECTED.value
        if report["force_feedback"] is not None:
            published["force_feedback"] = report["force_feedback"]
        write_json_atomic(paths.metadata, published)

    if terminal is not None:
        attempt(lambda: write_json_atomic(paths.rejection, {
            "schema_version": SCHEMA_VERSION, "session_id": report["session_id"], **terminal}))
    if not report["eligible_for_training"]:
        attempt(publish_metadata)
    if update_report or terminal is not None:
        attempt(lambda: write_json_atomic(paths.quality_report, report))
    if report["eligible_for_training"]:
        attempt(publish_metadata)
    if errors:
        raise errors[0]


def published_conflict(session_dir: Path, report: dict) -> str | None:
    """Motivo para um leitor recusar o relatório diante dos demais registros da sessão."""
    paths = SessionPaths(Path(session_dir))
    metadata = _load_json(paths.metadata)
    marked = paths.rejection.exists() or bool((metadata or {}).get("terminal_rejection"))
    if marked and not report.get("terminal_rejection"):
        return "rejeição terminal ausente do relatório"
    if ((marked or report.get("terminal_rejection"))
            and (metadata or {}).get("eligible_for_training") is True):
        return "rejeição terminal e metadata.json elegível"
    if (report.get("eligible_for_training") and report.get("session_writable")
            and metadata is not None and metadata.get("eligible_for_training") is not True):
        return "relatório elegível e metadata.json não elegível"
    return None


def iter_training_frames(
    session_dir: Path, *, annotations_path: Path | None = None
) -> Iterator[int]:
    """frame_id temporalmente válidos e fora de exclusões confirmadas.

    Apenas candidatos. Para treinamento use iter_eligible_frames.
    """
    paths = SessionPaths(Path(session_dir))
    metadata = _load_json(paths.metadata) or {}
    if (paths.rejection.exists() or metadata.get("terminal_rejection")
            or (_load_json(paths.quality_report) or {}).get("terminal_rejection")):
        raise ValidationError("Sessão com rejeição estrutural terminal.")
    captures = [None, None]
    for row in iter_rows(paths.frames, FRAMES_SCHEMA):
        captures[0] = row["capture_ns"] if captures[0] is None else captures[0]
        captures[1] = row["capture_ns"]
    target = metadata.get("target_fps") or 60
    notes = load_annotations(
        annotations_path or paths.annotations, metadata.get("session_id", ""),
        session_start_ns=captures[0],
        session_end_ns=None if captures[1] is None else captures[1] + 1_000_000_000 // target,
    )
    if notes.errors:
        raise ValidationError(f"Anotações inválidas: {notes.errors}")
    for row in iter_rows(paths.dataset, DATASET_SCHEMA):
        if row["valid"] and notes.status_of(row["capture_ns"]) != "confirmed":
            yield row["frame_id"]


def revoke_eligibility(session_dir: Path) -> None:
    """Sob trava exclusiva e marcador durável, revogar antes de substituir anotações."""
    paths = SessionPaths(session_dir)
    meta = _load_json(paths.metadata)
    if not meta or meta.get("schema_version") not in CURRENT_SCHEMAS:
        raise ValidationError("Metadata inválido.")
    if meta.get("eligible_for_training") is not False:
        write_json_atomic(paths.metadata, {**meta, "eligible_for_training": False,
                          "rejection_reasons": list(dict.fromkeys(
                              [*meta.get("rejection_reasons", []), SEMANTIC_PENDING]))})


@contextmanager
def eligible_frame_snapshot(session_dir: Path):
    """Uma validação por operação. A fábrica de passagens expira ao sair da trava."""
    from neuropilot.recorder import session_guard as guard

    directory = Path(session_dir)
    paths = SessionPaths(directory)
    try:
        with guard.session_lock(directory, read=True):
            original = guard.snapshot(directory)
            meta = _load_json(paths.metadata) or {}
            report = _load_json(paths.quality_report) or {}
            if (guard.incomplete(directory) or meta.get("eligible_for_training") is not True
                    or meta.get("rejection_reasons") != [] or meta.get("session_status") != "completed"
                    or meta.get("schema_version") not in CURRENT_SCHEMAS
                    or report.get("eligible_for_training") is not True
                    or published_conflict(directory, report)):
                raise ValidationError("Sessão inelegível ou publicação incompleta.")
            with guard.validation_slot(directory):
                current = validate_session(directory)
            if (not current["eligible_for_training"] or current["session_id"] != directory.name
                    or json.dumps(current, sort_keys=True) != json.dumps(report, sort_keys=True)):
                raise ValidationError("A publicação não corresponde à sessão atual.")
            active = True

            def check():
                if not active or guard.snapshot(directory) != original:
                    raise ValidationError("Leitura encerrada ou sessão alterada.")

            def frames():
                check()
                count = 0
                for frame_id in iter_training_frames(directory):
                    check()
                    count += 1
                    yield frame_id
                check()
                if count != current["frames"]["training_candidates"]:
                    raise ValidationError("Contagem divergente.")
            check()
            try:
                yield frames
            finally:
                active = False
    except (OSError, guard.Busy) as exc:
        raise ValidationError(str(exc)) from exc



def iter_eligible_segments(session_dir: Path) -> Iterator[list[int]]:
    """IDs elegíveis em sequências contínuas. Janelas temporais nunca podem juntar duas delas.

    Uma sequência também termina onde há frame inválido ou exclusão dentro do segmento.
    """
    with eligible_frame_snapshot(session_dir) as frames:
        boundaries = seg.starts(SessionPaths(Path(session_dir)))
        run: list[int] = []
        for frame_id in frames():
            if run and (frame_id != run[-1] + 1 or frame_id in boundaries):
                yield run
                run = []
            run.append(frame_id)
        if run:
            yield run


def iter_eligible_frames(session_dir: Path) -> Iterator[int]:
    """Consumo avulso. Cada nova chamada exige revalidação integral."""
    with eligible_frame_snapshot(session_dir) as frames:
        yield from frames()
