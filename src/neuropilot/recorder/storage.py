"""Persistência incremental: schemas Parquet explícitos, JSONL de relógio e metadados (I4-B)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
import shutil
import time
from typing import Iterator, Mapping

from evdev import ecodes
import pyarrow as pa
import pyarrow.parquet as pq

from neuropilot.recorder.config import SessionPaths, StorageConfig
from neuropilot.recorder.contracts import clock_sample_from_json_line, clock_sample_to_json_line
from neuropilot.recorder.sync import ClockPairSample

GIB = 1024**3
FF_GAIN = 0x60  # códigos abaixo disto em EV_FF são identificadores de efeito


class StorageError(RuntimeError):
    """Falha de escrita, leitura ou validação de artefato."""


def _schema(*columns: tuple) -> pa.Schema:
    # (nome, tipo) é obrigatório; (nome, tipo, True) é nullable.
    return pa.schema([pa.field(c[0], c[1], nullable=len(c) == 3) for c in columns])


S, I32, I64, F32, F64, B = pa.string(), pa.int32(), pa.int64(), pa.float32(), pa.float64(), pa.bool_()
_AXES = ("throttle", "yaw", "pitch", "roll")

FRAMES_SCHEMA = _schema(
    ("session_id", S), ("frame_id", I64), ("capture_ns", I64), ("pts_ns", I64), ("valid", B),
    ("source_pts_raw", I64), ("source_time_base_num", I32), ("source_time_base_den", I32),
    ("source_clock", S), ("source_timestamp_ns", I64), ("pts_raw", I64, True),
    ("pts_time_base_num", I32), ("pts_time_base_den", I32), ("conversion_uncertainty_ns", I64),
    ("clock_reliable", B), ("frame_interval_ns", I64, True), ("duplicate_frame", B),
    ("gap_detected", B), ("timestamp_regression", B), ("raw_checksum", S, True),
    ("invalid_reason", S, True), ("clock_reason", S, True),
)

ACTIONS_SCHEMA = _schema(
    ("session_id", S), ("action_id", I64), ("timestamp_ns", I64), ("record_type", S),
    ("record_subtype", S), ("event_type", I32, True), ("event_code", I32, True),
    ("event_value", I32, True),
    *((f"{axis}_raw", I32, True) for axis in _AXES),
    *((axis, F32, True) for axis in _AXES),
    ("kernel_timestamp_ns", I64, True), ("received_ns", I64), ("snapshot_timestamp_ns", I64, True),
    *((f"{axis}_updated_ns", I64, True) for axis in _AXES),
    ("state_valid", B), ("syn_group_id", I64), ("invalid_reason", S, True),
    ("syn_group_end", B, True), ("syn_report_timestamp_ns", I64, True), ("acquisition_span_ns", I64),
)

DATASET_SCHEMA = _schema(
    ("session_id", S), ("frame_id", I64), ("capture_ns", I64), ("action_id", I64, True),
    ("action_ns", I64, True), ("delta_ns", I64, True),
    *((axis, F32, True) for axis in _AXES),
    ("valid", B), ("pts_ns", I64), ("elapsed_ms", F64, True),
    *((f"{axis}_raw", I32, True) for axis in _AXES),
    ("control_age_ms", F64, True), ("last_physical_event_ns", I64, True),
    ("last_physical_event_age_ms", F64, True), ("action_record_type", S, True),
    ("action_record_subtype", S, True), ("action_available_ns", I64, True),
    ("event_received_after_frame", B), ("frame_interval_ms", F64, True), ("duplicate_frame", B),
    ("gap_detected", B), ("clock_reliable", B), ("conversion_uncertainty_ns", I64),
    ("invalid_reason", S, True), ("invalidation_action_id", I64, True),
)

FEEDBACK_SCHEMA = _schema(
    ("session_id", S), ("feedback_id", I64), ("feedback_timestamp_ns", I64), ("received_ns", I64),
    ("event_type", I32), ("event_code", I32), ("event_value", I32), ("effect_id", I32, True),
)


def _check_value(field: pa.Field, value: object) -> None:
    """Sem coerção silenciosa: float em coluna inteira ou bool como número são rejeitados."""
    if value is None:
        ok = field.nullable
    elif pa.types.is_integer(field.type):
        limit = 2 ** (field.type.bit_width - 1)
        ok = type(value) is int and -limit <= value < limit
    elif pa.types.is_floating(field.type):
        ok = type(value) in (float, int)
    elif pa.types.is_boolean(field.type):
        ok = type(value) is bool
    else:
        ok = type(value) is str
    if not ok:
        raise StorageError(f"Valor inválido na coluna {field.name} ({field.type}): {value!r}")


class ParquetBatchWriter:
    """Escrita por lotes em arquivo temporário; só o close() bem-sucedido publica o destino.

    Memória limitada a um lote. Após qualquer falha o escritor é descartado.
    """

    def __init__(self, path: Path, schema: pa.Schema, *, batch_size: int = 2048) -> None:
        if batch_size <= 0:
            raise ValueError("batch_size deve ser positivo.")
        self.path = Path(path)
        if self.path.exists():
            raise StorageError(f"Não sobrescrevo artefato existente: {self.path}")
        self.temp_path = SessionPaths.temp_path(self.path)
        self.schema = schema
        self.batch_size = batch_size
        self.rows_written = 0
        self._buffer: list[dict] = []
        self._state = "open"
        try:
            self._writer = pq.ParquetWriter(self.temp_path, schema)
        except (OSError, pa.ArrowException) as exc:
            raise StorageError(f"Não foi possível abrir {self.temp_path}: {exc}") from exc

    @property
    def buffered(self) -> int:
        return len(self._buffer)

    def add(self, record: object) -> None:
        """Aceita um mapeamento ou um dataclass com os nomes das colunas."""
        self._require_open()
        try:
            if isinstance(record, Mapping):
                if set(record) != set(self.schema.names):
                    raise StorageError(f"Colunas divergentes do schema: {sorted(record)}")
                row = dict(record)
            else:
                row = {name: getattr(record, name) for name in self.schema.names}
            for field in self.schema:
                _check_value(field, row[field.name])
            self._buffer.append(row)
            if len(self._buffer) >= self.batch_size:
                self._flush()
        except BaseException:
            self.abort()
            raise

    def _flush(self) -> None:
        if not self._buffer:
            return
        try:
            self._writer.write_table(pa.Table.from_pylist(self._buffer, schema=self.schema))
        except (OSError, pa.ArrowException) as exc:
            raise StorageError(f"Falha de escrita em {self.path.name}: {exc}") from exc
        self.rows_written += len(self._buffer)
        self._buffer.clear()

    def _require_open(self) -> None:
        if self._state != "open":
            raise StorageError(f"Escritor de {self.path.name} está {self._state}.")

    def close(self) -> None:
        if self._state == "closed":
            return
        self._require_open()
        try:
            self._flush()
            self._writer.close()
            with open(self.temp_path, "rb") as handle:
                os.fsync(handle.fileno())
            os.replace(self.temp_path, self.path)
        except (OSError, pa.ArrowException) as exc:
            self.abort()
            raise StorageError(f"Falha ao finalizar {self.path.name}: {exc}") from exc
        except BaseException:
            self.abort()
            raise
        self._state = "closed"

    def abort(self) -> None:
        if self._state != "open":
            return
        self._state = "aborted"
        self._buffer.clear()
        try:
            self._writer.close()
        except (OSError, pa.ArrowException):
            pass
        self.temp_path.unlink(missing_ok=True)

    def __enter__(self) -> "ParquetBatchWriter":
        return self

    def __exit__(self, exc_type, _exc, _tb) -> None:
        if exc_type is None:
            self.close()
        else:
            self.abort()


def iter_rows(path: Path, schema: pa.Schema, *, batch_size: int = 2048) -> Iterator[dict]:
    """Leitura em streaming; exige schema idêntico (nomes, tipos e nulidade)."""
    try:
        with pq.ParquetFile(path) as parquet:
            if not parquet.schema_arrow.equals(schema, check_metadata=False):
                raise StorageError(f"Schema inesperado em {Path(path).name}.")
            if not parquet.metadata.num_row_groups:  # arquivo válido sem linhas
                return
            for batch in parquet.iter_batches(batch_size=batch_size):
                yield from batch.to_pylist()
    except (OSError, pa.ArrowException) as exc:
        raise StorageError(f"Falha de leitura em {Path(path).name}: {exc}") from exc


class JsonlClockSink:
    """ClockSampleSink: clock_samples.jsonl permanente, sem sobrescrever, um flush por amostra."""

    def __init__(self, path: Path) -> None:
        self._handle = Path(path).open("x", encoding="utf-8")

    def write(self, sample: ClockPairSample) -> None:
        self._handle.write(clock_sample_to_json_line(sample))
        self._handle.flush()

    def close(self) -> None:
        if not self._handle.closed:
            try:
                self._handle.flush()
                os.fsync(self._handle.fileno())
            finally:
                self._handle.close()


def iter_clock_samples(path: Path) -> Iterator[ClockPairSample]:
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            yield clock_sample_from_json_line(line)


@dataclass(frozen=True)
class FeedbackRecord:
    """Evento de Force Feedback observado, com os valores originais. Não é ação nem alvo."""

    session_id: str
    feedback_id: int
    feedback_timestamp_ns: int
    received_ns: int
    event_type: int
    event_code: int
    event_value: int
    effect_id: int | None


def feedback_record_from_event(
    session_id: str, feedback_id: int, event: object, received_ns: int
) -> FeedbackRecord | None:
    """None para eventos que não são EV_FF/EV_FF_STATUS. Nada é interpretado."""
    event_type, code = int(event.type), int(event.code)
    if event_type == ecodes.EV_FF:
        effect_id = code if code < FF_GAIN else None
    elif event_type == ecodes.EV_FF_STATUS:
        effect_id = code
    else:
        return None
    return FeedbackRecord(
        session_id=session_id,
        feedback_id=feedback_id,
        feedback_timestamp_ns=int(event.sec) * 1_000_000_000 + int(event.usec) * 1_000,
        received_ns=received_ns,
        event_type=event_type,
        event_code=code,
        event_value=int(event.value),
        effect_id=effect_id,
    )


FEEDBACK_LIMITATIONS = (
    "Somente a ocorrência de comandos; sem intensidade nem duração.",
    "value=1 não significa vibração ativa.",
    "Timestamp é o da entrega no SYN_REPORT, podendo ser posterior ao comando.",
    "Captura exclusiva (grab) por outro processo ocultaria os eventos.",
    "Ausência de eventos não comprova ausência de vibração ou colisão.",
)


def feedback_summary(
    *,
    capabilities: dict | None,
    capture_available: bool,
    events_observed: int = 0,
    events_lost: int = 0,
    failures: tuple[str, ...] = (),
) -> dict:
    """Bloco para metadata.json e quality_report.json. Não participa da elegibilidade."""
    codes = None if capabilities is None else capabilities.get(ecodes.EV_FF, [])
    status = (
        "unavailable" if not capture_available
        else "compromised" if events_lost or failures
        else "captured_events" if events_observed
        else "available_no_events"
    )
    return {
        "status": status,
        "device_capabilities": None if capabilities is None else {
            "ev_ff_codes": sorted(int(c[0] if isinstance(c, tuple) else c) for c in codes),
            "ev_ff_status": ecodes.EV_FF_STATUS in capabilities,
        },
        "events_observed": events_observed if capture_available else None,
        "events_lost": events_lost,
        "failures": list(failures),
        "limitations": list(FEEDBACK_LIMITATIONS),
    }


class ActionJournal:
    """actions.jsonl: cópia incremental dos registros brutos, só para diagnóstico.

    Cada lote sofre flush (sobrevive à queda do processo); fsync a cada `fsync_interval_s`
    (janela de perda em queda de energia). Sem recuperação automática.
    """

    def __init__(self, path: Path, *, fsync_interval_s: float = 1.0) -> None:
        self.path = Path(path)
        self._interval_s = fsync_interval_s
        try:
            self._handle = self.path.open("x", encoding="utf-8")
        except OSError as exc:
            raise StorageError(f"Não foi possível criar {self.path.name}: {exc}") from exc
        self._synced_at = time.monotonic()

    def write_batch(self, records: list) -> None:
        if not records:
            return
        try:
            self._handle.write(
                "".join(json.dumps(asdict(r), allow_nan=False) + "\n" for r in records)
            )
            self._handle.flush()
            if time.monotonic() - self._synced_at >= self._interval_s:
                os.fsync(self._handle.fileno())
                self._synced_at = time.monotonic()
        except (OSError, TypeError, ValueError) as exc:
            raise StorageError(f"Falha de escrita em {self.path.name}: {exc}") from exc

    def close(self) -> None:
        if self._handle.closed:
            return
        try:
            self._handle.flush()
            os.fsync(self._handle.fileno())
        except OSError as exc:
            raise StorageError(f"Falha ao finalizar {self.path.name}: {exc}") from exc
        finally:
            self._handle.close()


def write_json_atomic(path: Path, data: dict) -> None:
    temp = SessionPaths.temp_path(Path(path))
    try:
        with temp.open("w", encoding="utf-8") as handle:
            json.dump(data, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp, path)
    except (OSError, TypeError, ValueError) as exc:
        temp.unlink(missing_ok=True)
        raise StorageError(f"Falha ao gravar {Path(path).name}: {exc}") from exc


def has_free_space(
    path: Path, config: StorageConfig, *, starting: bool, usage_fn=shutil.disk_usage
) -> bool:
    """Mínimo para iniciar ou, durante a gravação, limiar de interrupção segura."""
    minimum = config.min_free_start_gib if starting else config.min_free_stop_gib
    return usage_fn(path).free >= minimum * GIB
