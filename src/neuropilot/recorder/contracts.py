"""Interfaces do I4 (DATASET.md v1.1). Implementações pertencem aos próximos subincrementos."""

from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Iterable, Protocol

from neuropilot.recorder.config import SessionPaths, SessionState
from neuropilot.recorder.controller import ActionRecord
from neuropilot.recorder.sync import (
    ClockPairSample,
    FrameRecord,
    RawVideoFrame,
    SynchronizedSample,
    SyncMetrics,
)

CLOCK_SAMPLE_FIELDS = ("mono_before_ns", "real_ns", "mono_after_ns")


INT64_MIN, INT64_MAX = -(2**63), 2**63 - 1


def _require_int64(name: str, value: object) -> int:
    # type() e não isinstance(): bool é subclasse de int; float perderia precisão.
    if type(value) is not int or not INT64_MIN <= value <= INT64_MAX:
        raise ValueError(f"clock_samples.jsonl: {name} deve ser inteiro int64, recebido {value!r}")
    return value


def clock_sample_to_json_line(sample: ClockPairSample) -> str:
    """Serializa uma amostra original para clock_samples.jsonl (sem valores derivados)."""
    data = {name: _require_int64(name, getattr(sample, name)) for name in CLOCK_SAMPLE_FIELDS}
    return json.dumps(data) + "\n"


def clock_sample_from_json_line(line: str) -> ClockPairSample:
    data = json.loads(line)
    if not isinstance(data, dict):
        raise ValueError("clock_samples.jsonl: cada linha deve ser um objeto JSON.")
    missing = [name for name in CLOCK_SAMPLE_FIELDS if name not in data]
    if missing:
        raise ValueError(f"clock_samples.jsonl: campos ausentes: {missing}")
    return ClockPairSample(
        **{name: _require_int64(name, data[name]) for name in CLOCK_SAMPLE_FIELDS}
    )


@dataclass(frozen=True)
class SessionEligibility:
    """Decisão global de elegibilidade para treinamento (independe de `valid` por linha)."""

    eligible: bool
    reasons: tuple[str, ...]


def _is_count(value: object, minimum: int = 0) -> bool:
    return type(value) is int and value >= minimum


def _capture_evidence_problem(evidence: object) -> str | None:
    """Valida o bloco stats()["integrity"] contra as invariantes do IntegrityLedger."""
    if not isinstance(evidence, dict):
        return "capture_integrity_malformed"
    loss = evidence.get("unrecoverable_integrity_loss")
    total = evidence.get("total")
    counts = evidence.get("counts_by_type")
    events = evidence.get("initial_events")
    truncated = evidence.get("truncated")
    if not (
        type(loss) is bool
        and type(truncated) is bool
        and type(evidence.get("producers_stopped")) is bool
        and _is_count(total)
        and isinstance(counts, dict)
        and all(isinstance(k, str) and _is_count(v, 1) for k, v in counts.items())
        and isinstance(events, list)
        and all(isinstance(e, dict) and isinstance(e.get("reason"), str) for e in events)
    ):
        return "capture_integrity_malformed"
    retained = [e["reason"] for e in events]
    if (
        loss != (total > 0)
        or sum(counts.values()) != total
        or len(events) > total
        or (total > 0 and not events)
        or truncated != (total > len(events))
        or any(retained.count(r) > counts.get(r, 0) for r in set(retained))
    ):
        return "capture_integrity_contradictory"
    return None


def evaluate_session_eligibility(
    *,
    sync_metrics: SyncMetrics | None,
    stream_consumed_fully: bool,
    capture_integrity: dict | None,
) -> SessionEligibility:
    """Só é elegível com evidência completa, consistente e sem perda (fail-closed).

    `capture_integrity` é o bloco `stats()["integrity"]` do recorder, lido após
    `stop()` retornar normalmente e a drenagem final com `drain_records()`.
    """
    reasons: list[str] = []
    if stream_consumed_fully is not True:
        reasons.append("sync_stream_not_fully_consumed")
    if sync_metrics is None:
        reasons.append("sync_metrics_missing")
    elif not isinstance(sync_metrics, SyncMetrics):
        reasons.append("sync_metrics_malformed")
    elif (
        sync_metrics.session_valid is not True
        or sync_metrics.unrecoverable_integrity_loss is not False
        or sync_metrics.integrity_loss_total
    ):
        reasons.extend(sync_metrics.session_rejection_reasons or ["session_invalid"])
    if capture_integrity is None:
        reasons.append("capture_integrity_missing")
    else:
        problem = _capture_evidence_problem(capture_integrity)
        if problem:
            reasons.append(problem)
        else:
            if not capture_integrity["producers_stopped"]:
                reasons.append("capture_producers_not_stopped")
            reasons.extend(f"capture_{k}" for k in capture_integrity["counts_by_type"])
    return SessionEligibility(eligible=not reasons, reasons=tuple(reasons))


class ActionSource(Protocol):
    """Fase A. Único método de consumo permitido: drain_records() (inclusive após stop())."""

    def drain_records(self) -> list[ActionRecord]: ...

    def stop(self) -> None:
        """Retorna somente com produtores encerrados; caso contrário lança ControllerShutdownError."""

    @property
    def stop_requested(self) -> bool: ...

    @property
    def stop_confirmed(self) -> bool: ...

    def stats(self) -> dict: ...


class ClockSampleSink(Protocol):
    """Fase A. Persiste cada amostra original (>= 1 Hz, incluindo início e fim)."""

    def write(self, sample: ClockPairSample) -> None: ...

    def close(self) -> None: ...


class FrameSource(Protocol):
    """Fase B. Fornece frames com o PTS real do arquivo (`pts_raw`), nunca estimado por FPS."""

    def iter_raw_frames(self, paths: SessionPaths) -> Iterable[RawVideoFrame]: ...


class DatasetSink(Protocol):
    """Fase B. Escreve em arquivos temporários; nada vira elegível antes de `publish`."""

    def write_frames(self, frames: Iterable[FrameRecord]) -> None: ...

    def write_actions(self, actions: Iterable[ActionRecord]) -> None: ...

    def write_samples(self, samples: Iterable[SynchronizedSample]) -> None: ...

    def publish(self, eligibility: SessionEligibility, metadata: dict) -> SessionState: ...
