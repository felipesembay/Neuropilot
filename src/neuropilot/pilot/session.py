"""Isolated Shadow Mode session storage, bounded incremental persistence, dual behavioral quality report, and manual annotations (E06-I2).

Guarantees:
- Strictly isolated under `data/shadow_sessions/<session_id>/` (NEVER touches `data/sessions/` or training snapshots).
- Preserves int64 timestamps in Parquet and serializes them as strings in JSON API payloads.
- Computes BOTH behavioral analyses using audited BC v2.0 metrics:
  1. Causal capture-aligned comparison (`causal_action_ts_ns <= capture_ns`).
  2. Operational prediction-available comparison (human command at `prediction_available_ns`).
- NEVER fabricates unmeasured telemetry (altitude, velocity, collision, position).
"""

from __future__ import annotations

from dataclasses import asdict
from datetime import datetime, timezone
import fcntl
import hashlib
import hmac
import json
import os
from pathlib import Path
import queue
import re
import secrets
import shutil
import stat
import threading
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from neuropilot.bc.config import TARGET_ORDER
from neuropilot.bc.evaluation.activity_metrics import compute_activity_and_natural_piloting_metrics
from neuropilot.bc.evaluation.diagnostics import compute_prediction_diagnostics
from neuropilot.bc.evaluation.event_metrics import evaluate_temporal_events
from neuropilot.bc.evaluation.metrics import evaluate_predictions
from neuropilot.pilot.contracts import (
    ANNOTATION_CATEGORIES,
    NO_ACTUATION_POLICY,
    SHADOW_MODE_BANNER,
    ShadowAnnotation,
)

SHADOW_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{1,79}$")

FRAMES_SCHEMA = pa.schema(
    [
        ("session_id", pa.string()),
        ("frame_id", pa.int64()),
        ("capture_timestamp_ns", pa.int64()),
        ("available_timestamp_ns", pa.int64()),
        ("width", pa.int32()),
        ("height", pa.int32()),
        ("dropped_before", pa.int32()),
        ("repeated", pa.bool_()),
        ("valid", pa.bool_()),
        ("invalid_reason", pa.string()),
    ]
)

HUMAN_ACTIONS_SCHEMA = pa.schema(
    [
        ("session_id", pa.string()),
        ("action_id", pa.int64()),
        ("timestamp_ns", pa.int64()),
        ("received_ns", pa.int64()),
        ("throttle", pa.float64()),
        ("yaw", pa.float64()),
        ("pitch", pa.float64()),
        ("roll", pa.float64()),
        ("valid", pa.bool_()),
        ("invalid_reason", pa.string()),
    ]
)

PREDICTIONS_SCHEMA = pa.schema(
    [
        ("session_id", pa.string()),
        ("prediction_id", pa.int64()),
        ("frame_id", pa.int64()),
        ("capture_timestamp_ns", pa.int64()),
        ("frame_available_ns", pa.int64()),
        ("inference_start_ns", pa.int64()),
        ("inference_end_ns", pa.int64()),
        ("prediction_available_ns", pa.int64()),
        ("checkpoint_id", pa.string()),
        ("checkpoint_sha256", pa.string()),
        ("pred_throttle", pa.float64()),
        ("pred_yaw", pa.float64()),
        ("pred_pitch", pa.float64()),
        ("pred_roll", pa.float64()),
        ("human_causal_action_id", pa.int64()),
        ("human_causal_timestamp_ns", pa.int64()),
        ("human_causal_delta_ns", pa.int64()),
        ("human_causal_throttle", pa.float64()),
        ("human_causal_yaw", pa.float64()),
        ("human_causal_pitch", pa.float64()),
        ("human_causal_roll", pa.float64()),
        ("human_operational_action_id", pa.int64()),
        ("human_operational_timestamp_ns", pa.int64()),
        ("human_operational_delta_ns", pa.int64()),
        ("human_operational_throttle", pa.float64()),
        ("human_operational_yaw", pa.float64()),
        ("human_operational_pitch", pa.float64()),
        ("human_operational_roll", pa.float64()),
        ("preprocess_ms", pa.float64()),
        ("h2d_ms", pa.float64()),
        ("inference_ms", pa.float64()),
        ("postprocess_ms", pa.float64()),
        ("latency_e2e_ms", pa.float64()),
        ("frame_age_ms", pa.float64()),
        ("valid", pa.bool_()),
        ("causal_valid", pa.bool_()),
        ("operational_valid", pa.bool_()),
        ("invalid_reason", pa.string()),
    ]
)

TELEMETRY_SCHEMA = pa.schema(
    [
        ("timestamp_ns", pa.int64()),
        ("capture_fps", pa.float64()),
        ("effective_inference_hz", pa.float64()),
        ("capture_latency_ms", pa.float64()),
        ("preprocess_ms", pa.float64()),
        ("h2d_ms", pa.float64()),
        ("inference_ms", pa.float64()),
        ("postprocess_ms", pa.float64()),
        ("e2e_ms", pa.float64()),
        ("frame_age_ms", pa.float64()),
        ("jitter_ms", pa.float64()),
        ("dropped_frames", pa.int64()),
        ("repeated_frames", pa.int64()),
        ("stale_frames", pa.int64()),
        ("missed_deadlines", pa.int64()),
        ("invalid_commands", pa.int64()),
        ("causality_violations", pa.int64()),
        ("cpu_percent", pa.float64()),
        ("ram_rss_mib", pa.float64()),
        ("gpu_util_percent", pa.float64()),
        ("vram_allocated_mib", pa.float64()),
        ("vram_reserved_mib", pa.float64()),
        ("gpu_mem_used_mib", pa.float64()),
    ]
)


def default_shadow_session_id(prefix: str = "shadow") -> str:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    return f"{prefix}_{stamp}"


def validate_shadow_session_id(session_id: str) -> str:
    if not SHADOW_SESSION_ID_RE.match(session_id) or ".." in session_id:
        raise ValueError(f"Invalid shadow session_id: {session_id!r}")
    return session_id


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


class ShadowSessionConflictError(RuntimeError):
    """Raised when another Shadow Mode session is already active on the same sessions root."""


class ShadowSessionLock:
    """Exclusive non-blocking flock preventing simultaneous conflicting Shadow Mode runs."""

    def __init__(self, sessions_root: Path) -> None:
        self.sessions_root = Path(sessions_root)
        self.lock_path = self.sessions_root / ".shadow.lock"
        self._fh = None

    def acquire(self, session_id: str) -> None:
        self.sessions_root.mkdir(parents=True, exist_ok=True)
        fh = self.lock_path.open("a+", encoding="utf-8")
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            fh.close()
            raise ShadowSessionConflictError(
                f"Another Shadow Mode session holds lock {self.lock_path}."
            ) from exc
        fh.seek(0)
        fh.truncate()
        fh.write(json.dumps({"pid": os.getpid(), "session_id": session_id, "acquired_utc": datetime.now(timezone.utc).isoformat()}))
        fh.flush()
        self._fh = fh

    def release(self) -> None:
        if self._fh is not None:
            try:
                # Clear stale PID/session_id metadata while still holding LOCK_EX so diagnostics never mislead.
                self._fh.seek(0)
                self._fh.truncate()
                self._fh.flush()
            except OSError:
                pass
            try:
                fcntl.flock(self._fh.fileno(), fcntl.LOCK_UN)
            except OSError:
                pass
            try:
                self._fh.close()
            except OSError:
                pass
            self._fh = None

    @staticmethod
    def owner_info(sessions_root: Path) -> dict[str, Any] | None:
        lock_path = Path(sessions_root) / ".shadow.lock"
        if not lock_path.is_file():
            return None
        try:
            raw = lock_path.read_text(encoding="utf-8").strip()
            return json.loads(raw) if raw else None
        except (OSError, json.JSONDecodeError):
            return None

    @staticmethod
    def is_locked(sessions_root: Path) -> bool:
        lock_path = Path(sessions_root) / ".shadow.lock"
        if not lock_path.exists():
            return False
        fh = lock_path.open("a+", encoding="utf-8")
        try:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            return False
        except BlockingIOError:
            return True
        finally:
            fh.close()


class BoundedSessionWriter:
    """Incremental bounded-queue Parquet/JSONL/log writer for a Shadow Mode session."""

    def __init__(
        self,
        session_dir: Path,
        *,
        queue_maxsize: int = 512,
        flush_batch_size: int = 32,
        write_hook: Callable[[str, list[dict[str, Any]]], None] | None = None,
    ) -> None:
        self.session_dir = Path(session_dir)
        self.session_dir.mkdir(parents=True, exist_ok=False)
        self.queue_maxsize = max(8, int(queue_maxsize))
        self.flush_batch_size = max(1, int(flush_batch_size))
        self._write_hook = write_hook

        self._queue: queue.Queue[tuple[str, dict[str, Any]] | None] = queue.Queue(maxsize=self.queue_maxsize)
        self._lock = threading.Lock()
        self._overflow_count = 0
        self._error: str | None = None
        self._written_counts: dict[str, int] = {
            "frames": 0,
            "human_actions": 0,
            "predictions": 0,
            "telemetry": 0,
        }
        self._schemas = {
            "frames": FRAMES_SCHEMA,
            "human_actions": HUMAN_ACTIONS_SCHEMA,
            "predictions": PREDICTIONS_SCHEMA,
            "telemetry": TELEMETRY_SCHEMA,
        }
        self._paths = {
            "frames": self.session_dir / "frames.parquet",
            "human_actions": self.session_dir / "human_actions.parquet",
            "predictions": self.session_dir / "predictions.parquet",
            "telemetry": self.session_dir / "telemetry.parquet",
        }
        self.log_path = self.session_dir / "shadow.log"
        self.annotations_path = self.session_dir / "annotations.jsonl"
        self.annotations_path.touch(exist_ok=True)
        self.log_path.touch(exist_ok=True)

        self._writers: dict[str, pq.ParquetWriter] = {}
        self._buffers: dict[str, list[dict[str, Any]]] = {k: [] for k in self._schemas}
        self._thread: threading.Thread | None = None
        self._started = False

    def start(self) -> None:
        if self._started:
            return
        self._started = True
        self._thread = threading.Thread(
            target=self._run, name="neuropilot-shadow-writer", daemon=True
        )
        self._thread.start()

    def log(self, message: str) -> None:
        ts = datetime.now(timezone.utc).isoformat()
        try:
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(f"[{ts}] {message}\n")
        except OSError as exc:
            with self._lock:
                self._error = self._error or f"log_write_error: {exc}"

    def enqueue(self, stream: str, row: dict[str, Any]) -> bool:
        if stream not in self._schemas:
            raise ValueError(f"Unknown writer stream: {stream!r}")
        try:
            self._queue.put_nowait((stream, row))
            return True
        except queue.Full:
            with self._lock:
                self._overflow_count += 1
            return False

    def _flush_stream(self, stream: str) -> None:
        rows = self._buffers[stream]
        if not rows:
            return
        if self._write_hook is not None:
            self._write_hook(stream, rows)
        schema = self._schemas[stream]
        cols = {field.name: [r.get(field.name) for r in rows] for field in schema}
        table = pa.table(cols, schema=schema)
        writer = self._writers.get(stream)
        if writer is None:
            writer = pq.ParquetWriter(self._paths[stream], schema)
            self._writers[stream] = writer
        writer.write_table(table)
        with self._lock:
            self._written_counts[stream] += len(rows)
        rows.clear()

    def _run(self) -> None:
        try:
            while True:
                item = self._queue.get()
                if item is None:
                    break
                stream, row = item
                self._buffers[stream].append(row)
                if len(self._buffers[stream]) >= self.flush_batch_size:
                    self._flush_stream(stream)
            for stream in self._schemas:
                self._flush_stream(stream)
        except Exception as exc:
            with self._lock:
                self._error = f"persistence_error: {type(exc).__name__}: {exc}"
            self.log(f"ERROR persistence writer failed: {type(exc).__name__}: {exc}")
        finally:
            # Ensure every expected parquet exists even if 0 rows were recorded (unless I/O failed)
            for stream, schema in self._schemas.items():
                try:
                    writer = self._writers.get(stream)
                    if writer is not None:
                        writer.close()
                    elif not self._paths[stream].exists() and self._error is None:
                        empty_cols = {f.name: pa.array([], type=f.type) for f in schema}
                        pq.write_table(pa.table(empty_cols, schema=schema), self._paths[stream])
                except Exception as exc:
                    with self._lock:
                        self._error = self._error or f"persistence_close_error: {type(exc).__name__}: {exc}"

    def close(self) -> dict[str, Any]:
        if self._started:
            # Put sentinel (drop oldest if queue is jammed so shutdown never deadlocks)
            while True:
                try:
                    self._queue.put(None, timeout=1.0)
                    break
                except queue.Full:
                    try:
                        self._queue.get_nowait()
                        with self._lock:
                            self._overflow_count += 1
                    except queue.Empty:
                        pass
            if self._thread is not None:
                self._thread.join(timeout=10.0)
            self._started = False
        return self.status()

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "queue_size": self._queue.qsize(),
                "queue_maxsize": self.queue_maxsize,
                "overflow_count": self._overflow_count,
                "error": self._error,
                "written_counts": dict(self._written_counts),
            }


def _evaluate_alignment_block(
    *,
    session_id: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    frame_ids: Sequence[int],
    capture_ns: Sequence[int],
    delta_ns: Sequence[int],
    target_hz: float,
    label: str,
) -> dict[str, Any]:
    """Run audited BC v2.0 regression, diagnostics, activity, and temporal event metrics."""
    n = int(y_true.shape[0])
    if n == 0:
        return {
            "alignment_mode": label,
            "n_valid_samples": 0,
            "available": False,
            "reason": "no_valid_associated_samples",
        }

    sids = [session_id] * n
    segs = [0] * n
    nominal_dt_ms = 1000.0 / max(float(target_hz), 1e-3)

    reg = evaluate_predictions(y_true, y_pred, session_ids=sids)
    diag = compute_prediction_diagnostics(
        y_true,
        y_pred,
        session_ids=sids,
        segment_ids=segs,
        frame_ids=list(frame_ids),
        capture_ns=list(capture_ns),
        top_k_errors=min(12, n),
    )
    act = compute_activity_and_natural_piloting_metrics(
        y_true,
        y_pred,
        session_ids=sids,
        segment_ids=segs,
        capture_ns=list(capture_ns),
        nominal_dt_ms=nominal_dt_ms,
    )
    evt = evaluate_temporal_events(
        y_true,
        y_pred,
        session_ids=sids,
        segment_ids=segs,
        capture_ns=list(capture_ns),
        tolerance_ms=150.0,
        nominal_dt_ms=nominal_dt_ms,
    )

    # Operational diagnostic indicators explicitly requested by Addendum Section 5
    pred_thr = y_pred[:, 0]
    true_thr = y_true[:, 0]
    thr_pct_le_005 = float(np.mean(pred_thr <= 0.05))
    thr_pct_ge_095 = float(np.mean(pred_thr >= 0.95))
    true_thr_pct_le_005 = float(np.mean(true_thr <= 0.05))

    pitch_std_ratio = diag["per_axis"]["pitch"]["pred_to_true_std_ratio"]
    roll_std_ratio = diag["per_axis"]["roll"]["pred_to_true_std_ratio"]
    osc_deltas = {
        ax: diag["per_axis"][ax]["pred_mean_abs_step"]
        for ax in TARGET_ORDER
    }
    onset_delays = {
        ax: evt["per_axis"][ax]["onset_delay_ms"]["mean"]
        for ax in TARGET_ORDER
    }

    delta_arr_ms = np.asarray(delta_ns, dtype=np.float64) / 1e6
    flags: list[str] = []
    if true_thr_pct_le_005 > 0.01 and thr_pct_le_005 == 0.0:
        flags.append("absence_of_throttle_reduction_le_0.05")
    if thr_pct_ge_095 > 0.25:
        flags.append("high_throttle_saturation_ge_0.95")
    if pitch_std_ratio is not None and pitch_std_ratio < 0.35:
        flags.append("pitch_amplitude_collapse")
    if roll_std_ratio is not None and roll_std_ratio < 0.35:
        flags.append("roll_amplitude_collapse")
    macro_far = act["macro"].get("macro_false_activation_rate")
    if macro_far is not None and macro_far > 0.35:
        flags.append("elevated_false_activation_rate")

    return {
        "alignment_mode": label,
        "n_valid_samples": n,
        "available": True,
        "association_delta_ms": {
            "min": round(float(np.min(delta_arr_ms)), 3),
            "p50": round(float(np.percentile(delta_arr_ms, 50)), 3),
            "p95": round(float(np.percentile(delta_arr_ms, 95)), 3),
            "max": round(float(np.max(delta_arr_ms)), 3),
        },
        "regression": reg,
        "diagnostics": diag,
        "activity": act,
        "events": evt,
        "operational_diagnostics": {
            "pred_throttle_min": round(float(np.min(pred_thr)), 5),
            "pred_throttle_max": round(float(np.max(pred_thr)), 5),
            "pred_throttle_pct_le_005": round(thr_pct_le_005, 5),
            "true_throttle_pct_le_005": round(true_thr_pct_le_005, 5),
            "pred_throttle_pct_ge_095": round(thr_pct_ge_095, 5),
            "pitch_std_ratio": pitch_std_ratio,
            "roll_std_ratio": roll_std_ratio,
            "command_oscillation_mean_abs_delta": osc_deltas,
            "onset_delay_mean_ms": onset_delays,
            "diagnostic_flags": flags,
        },
    }


def compute_shadow_quality_report(
    session_dir: Path,
    *,
    session_id: str,
    checkpoint_id: str,
    checkpoint_sha256: str,
    target_hz: float,
    telemetry_summary: Mapping[str, Any],
    writer_status: Mapping[str, Any],
    stop_reason: str,
    failures: Sequence[str],
    failure_events: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute and persist `quality_report.json` with causal + operational dual analyses."""
    pred_path = Path(session_dir) / "predictions.parquet"
    causal_block: dict[str, Any] = {
        "alignment_mode": "causal_capture_aligned",
        "n_valid_samples": 0,
        "available": False,
        "reason": "predictions_parquet_missing",
    }
    operational_block: dict[str, Any] = {
        "alignment_mode": "operational_prediction_available",
        "n_valid_samples": 0,
        "available": False,
        "reason": "predictions_parquet_missing",
    }
    total_rows = 0
    valid_rows = 0
    causality_violations_in_file = 0

    if pred_path.is_file():
        tbl = pq.read_table(pred_path)
        total_rows = tbl.num_rows
        if total_rows > 0:
            rows = tbl.to_pylist()
            valid_rows = sum(1 for r in rows if r["valid"])

            # 1. Causal capture-aligned subset (human_causal_timestamp_ns <= capture_timestamp_ns)
            c_rows = [
                r
                for r in rows
                if r["valid"]
                and r["causal_valid"]
                and r["pred_throttle"] is not None
                and r["human_causal_throttle"] is not None
            ]
            causality_violations_in_file = sum(
                1
                for r in c_rows
                if int(r["human_causal_timestamp_ns"]) > int(r["capture_timestamp_ns"])
            )
            c_rows_clean = [
                r for r in c_rows if int(r["human_causal_timestamp_ns"]) <= int(r["capture_timestamp_ns"])
            ]
            if c_rows_clean:
                yt_c = np.array(
                    [
                        [
                            r["human_causal_throttle"],
                            r["human_causal_yaw"],
                            r["human_causal_pitch"],
                            r["human_causal_roll"],
                        ]
                        for r in c_rows_clean
                    ],
                    dtype=np.float64,
                )
                yp_c = np.array(
                    [
                        [r["pred_throttle"], r["pred_yaw"], r["pred_pitch"], r["pred_roll"]]
                        for r in c_rows_clean
                    ],
                    dtype=np.float64,
                )
                causal_block = _evaluate_alignment_block(
                    session_id=session_id,
                    y_true=yt_c,
                    y_pred=yp_c,
                    frame_ids=[int(r["frame_id"]) for r in c_rows_clean],
                    capture_ns=[int(r["capture_timestamp_ns"]) for r in c_rows_clean],
                    delta_ns=[int(r["human_causal_delta_ns"]) for r in c_rows_clean],
                    target_hz=target_hz,
                    label="causal_capture_aligned",
                )
            else:
                causal_block = {
                    "alignment_mode": "causal_capture_aligned",
                    "n_valid_samples": 0,
                    "available": False,
                    "reason": "no_valid_causal_pairs",
                }

            # 2. Operational prediction-available subset (human command at prediction_available_ns)
            o_rows = [
                r
                for r in rows
                if r["valid"]
                and r["operational_valid"]
                and r["pred_throttle"] is not None
                and r["human_operational_throttle"] is not None
            ]
            if o_rows:
                yt_o = np.array(
                    [
                        [
                            r["human_operational_throttle"],
                            r["human_operational_yaw"],
                            r["human_operational_pitch"],
                            r["human_operational_roll"],
                        ]
                        for r in o_rows
                    ],
                    dtype=np.float64,
                )
                yp_o = np.array(
                    [
                        [r["pred_throttle"], r["pred_yaw"], r["pred_pitch"], r["pred_roll"]]
                        for r in o_rows
                    ],
                    dtype=np.float64,
                )
                operational_block = _evaluate_alignment_block(
                    session_id=session_id,
                    y_true=yt_o,
                    y_pred=yp_o,
                    frame_ids=[int(r["frame_id"]) for r in o_rows],
                    capture_ns=[int(r["prediction_available_ns"]) for r in o_rows],
                    delta_ns=[int(r["human_operational_delta_ns"]) for r in o_rows],
                    target_hz=target_hz,
                    label="operational_prediction_available",
                )
            else:
                operational_block = {
                    "alignment_mode": "operational_prediction_available",
                    "n_valid_samples": 0,
                    "available": False,
                    "reason": "no_valid_operational_pairs",
                }

    compromised = bool(
        failures
        or stop_reason in ("controller_disconnected", "capture_loss", "capture_timeout", "persistence_error")
        or causality_violations_in_file > 0
    )
    report = {
        "report_version": "1.1",
        "mode": "shadow_only",
        "banner": SHADOW_MODE_BANNER,
        "actuation_policy": NO_ACTUATION_POLICY,
        "simulator_commands_sent": 0,
        "session_id": session_id,
        "checkpoint_id": checkpoint_id,
        "checkpoint_sha256": checkpoint_sha256,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "stop_reason": stop_reason,
        "compromised": compromised,
        "technical_status": "compromised" if compromised else "ok",
        "failures": list(failures),
        "failure_events": [dict(ev) for ev in (failure_events or [])],
        "predictions_total_rows": int(total_rows),
        "predictions_valid_rows": int(valid_rows),
        "causality_violations_in_parquet": int(causality_violations_in_file),
        "telemetry": dict(telemetry_summary),
        "persistence": dict(writer_status),
        "behavioral_metrics": {
            "metrics_version": "2.0",
            "causal_capture_aligned": causal_block,
            "operational_prediction_available": operational_block,
        },
        "scientific_disclaimers": [
            "Shadow Mode: nenhuma previsão foi enviada ao simulador FPV. O piloto humano manteve controle integral.",
            "Desempenho em Shadow Mode (malha aberta) não comprova capacidade de voo autônomo em malha fechada.",
            "Nenhuma telemetria de altitude, velocidade, colisão ou posição do simulador foi inferida ou fabricada.",
            "throttle = 0.5 é apenas o ponto médio estatístico de [0, 1], não uma garantia de sustentação.",
        ],
    }
    atomic_write_json(Path(session_dir) / "quality_report.json", report)
    return report


def load_shadow_annotations(session_dir: Path) -> list[dict[str, Any]]:
    ann_path = Path(session_dir) / "annotations.jsonl"
    if not ann_path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for line in ann_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    out.sort(key=lambda item: (int(item.get("start_ns", 0)), str(item.get("annotation_id", ""))))
    return out


def add_shadow_annotation(
    session_dir: Path,
    *,
    category: str,
    start_s: float,
    end_s: float,
    note: str = "",
) -> dict[str, Any]:
    if category not in ANNOTATION_CATEGORIES:
        raise ValueError(f"Unsupported category: {category!r}")
    if start_s < 0 or end_s < start_s:
        raise ValueError("Invalid interval: require 0 <= start_s <= end_s.")

    meta_path = Path(session_dir) / "metadata.json"
    base_ns = 0
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        base_ns = int(meta.get("first_capture_ns") or meta.get("started_monotonic_ns") or 0)

    ann = ShadowAnnotation(
        annotation_id=secrets.token_hex(8),
        category=category,
        start_ns=base_ns + int(round(start_s * 1e9)),
        end_ns=base_ns + int(round(end_s * 1e9)),
        start_s=float(start_s),
        end_s=float(end_s),
        note=note.strip()[:500],
        created_at_utc=datetime.now(timezone.utc).isoformat(),
    )
    payload = ann.to_json_dict()
    ann_path = Path(session_dir) / "annotations.jsonl"
    with ann_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
    return payload


def delete_shadow_annotation(session_dir: Path, annotation_id: str) -> bool:
    ann_path = Path(session_dir) / "annotations.jsonl"
    if not ann_path.is_file():
        return False
    existing = load_shadow_annotations(session_dir)
    kept = [a for a in existing if a.get("annotation_id") != annotation_id]
    if len(kept) == len(existing):
        return False
    tmp = ann_path.with_suffix(".jsonl.tmp")
    tmp.write_text(
        "".join(json.dumps(a, ensure_ascii=False) + "\n" for a in kept),
        encoding="utf-8",
    )
    os.replace(tmp, ann_path)
    return True


def _dir_storage_bytes(path: Path) -> int:
    total = 0
    try:
        for entry in os.scandir(path):
            if entry.is_file(follow_symlinks=False):
                total += entry.stat(follow_symlinks=False).st_size
    except OSError:
        pass
    return total


def discover_shadow_sessions(sessions_root: Path) -> list[dict[str, Any]]:
    """List recorded Shadow Mode sessions sorted newest-first without modifying legacy files."""
    root = Path(sessions_root)
    if not root.is_dir():
        return []
    entries: list[dict[str, Any]] = []
    for child in sorted(root.iterdir(), reverse=True):
        if not child.is_dir() or child.is_symlink() or child.name.startswith("."):
            continue
        meta_path = child / "metadata.json"
        if not meta_path.is_file():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        qr_path = child / "quality_report.json"
        qr: dict[str, Any] = {}
        if qr_path.is_file():
            try:
                qr = json.loads(qr_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                qr = {}
        causal = (qr.get("behavioral_metrics") or {}).get("causal_capture_aligned") or {}
        macro = (causal.get("regression") or {}).get("macro") or {}
        events_macro = (causal.get("events") or {}).get("macro") or {}
        telem = qr.get("telemetry") or {}
        failures = qr.get("failures") or meta.get("failures") or []
        stop_reason = qr.get("stop_reason") or meta.get("stop_reason")
        legacy_metrics = bool(
            qr
            and (
                qr.get("report_version") in (None, "1.0")
                or "active_inference_duration_s" not in telem
            )
        )
        if "technical_status" in qr:
            technical_status = str(qr["technical_status"])
        elif failures or stop_reason in (
            "controller_disconnected",
            "capture_loss",
            "capture_timeout",
            "persistence_error",
        ):
            technical_status = "compromised"
        elif meta.get("status") in ("preparing", "countdown", "starting", "running", "stopping"):
            technical_status = "in_progress"
        elif qr:
            technical_status = "ok"
        else:
            technical_status = "unknown"

        pred_total = int(qr.get("predictions_total_rows") or 0)
        causal_n = int(causal.get("n_valid_samples") or 0)
        valid_human_pct = (
            round(100.0 * causal_n / pred_total, 1) if pred_total > 0 else None
        )
        active_dur = telem.get("active_inference_duration_s")
        if active_dur is None:
            active_dur = telem.get("elapsed_s") or meta.get("duration_s")

        entries.append(
            {
                "session_id": meta.get("session_id", child.name),
                "started_at_utc": meta.get("started_at_utc"),
                "ended_at_utc": meta.get("ended_at_utc"),
                "status": meta.get("status", "unknown"),
                "technical_status": technical_status,
                "legacy_metrics": legacy_metrics,
                "stop_reason": stop_reason,
                "failures_count": len(failures),
                "checkpoint_id": meta.get("checkpoint_id"),
                "checkpoint_label": meta.get("checkpoint_label"),
                "architecture": meta.get("architecture"),
                "duration_s": active_dur,
                "active_duration_s": active_dur,
                "total_duration_s": telem.get("total_session_duration_s"),
                "effective_inference_hz": telem.get("effective_inference_hz"),
                "e2e_p95_ms": ((telem.get("latencies_ms") or {}).get("e2e_observable") or {}).get("p95"),
                "predictions_total": pred_total,
                "predictions_valid": qr.get("predictions_valid_rows", 0),
                "valid_human_assoc_pct": valid_human_pct,
                "causal_macro_mae": macro.get("macro_mae"),
                "causal_event_f1": events_macro.get("macro_event_f1"),
                "has_video": (child / "session.mp4").is_file(),
                "annotations_count": len(load_shadow_annotations(child)),
                "storage_bytes": _dir_storage_bytes(child),
                "simulator_commands_sent": 0,
            }
        )
    return entries


TERMINAL_SHADOW_STATUSES = frozenset({"completed", "compromised", "failed", "stopped", "cancelled"})


class ShadowSessionManagementError(RuntimeError):
    """Raised when a Shadow Mode trash/restore/purge operation is rejected for safety."""


class ShadowSessionManager:
    """Safe trash / restore / confirmed purge for Shadow Mode sessions (isolated from training datasets)."""

    def __init__(self, sessions_root: Path) -> None:
        self.root = Path(sessions_root).resolve()
        self.home = self.root.parent / f".{self.root.name}-explorer"
        self.trash = self.home / "trash"
        self._secret = secrets.token_bytes(32)
        self._op_lock = threading.Lock()

    def _check_roots(self) -> None:
        for p in (self.root, self.home, self.trash):
            if p.is_symlink() or (p.exists() and p.resolve() != p):
                raise ShadowSessionManagementError("Diretório de sessões Shadow Mode inseguro.")

    def list_trash(self) -> list[dict[str, Any]]:
        self._check_roots()
        return discover_shadow_sessions(self.trash)

    def preview(
        self,
        *,
        name: str,
        action: str,
        active_session_id: str | None = None,
    ) -> dict[str, Any]:
        self._check_roots()
        if action not in ("discard", "restore", "purge"):
            raise ShadowSessionManagementError(f"Ação inválida: {action!r}")
        validate_shadow_session_id(name)
        if active_session_id and active_session_id == name:
            raise ShadowSessionManagementError("Não é permitido alterar uma sessão Shadow Mode ativa.")
        if ShadowSessionLock.is_locked(self.root):
            owner = ShadowSessionLock.owner_info(self.root) or {}
            if owner.get("session_id") == name:
                raise ShadowSessionManagementError("Sessão bloqueada por processo Shadow Mode ativo.")

        source = self.root if action == "discard" else self.trash
        path = source / name
        if path.is_symlink() or not path.is_dir() or path.resolve().parent != source.resolve():
            raise ShadowSessionManagementError(f"Sessão Shadow Mode '{name}' indisponível para '{action}'.")

        meta_path = path / "metadata.json"
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                if meta.get("status") in ("preparing", "countdown", "starting", "running", "stopping"):
                    raise ShadowSessionManagementError(
                        f"Sessão '{name}' está em andamento ou finalizando (status={meta.get('status')})."
                    )
            except json.JSONDecodeError:
                pass

        info = path.lstat()
        digest = hmac.new(self._secret, digestmod=hashlib.sha256)
        digest.update(str((action, name, info.st_ino, info.st_ctime_ns)).encode("utf-8"))
        size = 0
        for entry in sorted(path.iterdir()):
            item = entry.lstat()
            if not stat.S_ISREG(item.st_mode) or item.st_dev != info.st_dev:
                raise ShadowSessionManagementError("Sessão contém links ou entradas não suportadas.")
            size += item.st_size
            digest.update(str((entry.name, item.st_ino, item.st_ctime_ns, item.st_size)).encode("utf-8"))

        if action == "restore" and (self.root / name).exists():
            raise ShadowSessionManagementError(f"Já existe uma sessão ativa com o nome '{name}'.")

        pred_rows = 0
        qr_path = path / "quality_report.json"
        if qr_path.is_file():
            try:
                pred_rows = int(json.loads(qr_path.read_text(encoding="utf-8")).get("predictions_total_rows") or 0)
            except (OSError, json.JSONDecodeError):
                pred_rows = 0

        return {
            "name": name,
            "action": action,
            "predictions_count": pred_rows,
            "storage_bytes": size,
            "token": digest.hexdigest(),
        }

    def apply(
        self,
        *,
        name: str,
        action: str,
        token: str,
        active_session_id: str | None = None,
    ) -> dict[str, Any]:
        with self._op_lock:
            snap = self.preview(name=name, action=action, active_session_id=active_session_id)
            if not secrets.compare_digest(snap["token"], token):
                raise ShadowSessionManagementError("A sessão mudou desde a prévia. Confirme novamente.")
            self.home.mkdir(mode=0o700, parents=True, exist_ok=True)
            self.trash.mkdir(mode=0o700, parents=True, exist_ok=True)
            if action == "discard":
                target = self.trash / name
                if target.exists():
                    raise ShadowSessionManagementError(f"Já existe '{name}' na lixeira.")
                os.replace(self.root / name, target)
            elif action == "restore":
                target = self.root / name
                if target.exists():
                    raise ShadowSessionManagementError(f"Já existe '{name}' nas sessões ativas.")
                os.replace(self.trash / name, target)
            elif action == "purge":
                shutil.rmtree(self.trash / name)
            return {"ok": True, "name": name, "action": action}


def load_shadow_session_detail(sessions_root: Path, session_id: str) -> dict[str, Any] | None:
    validate_shadow_session_id(session_id)
    sdir = (Path(sessions_root) / session_id).resolve()
    if sdir.parent != Path(sessions_root).resolve() or not sdir.is_dir():
        return None
    meta_path = sdir / "metadata.json"
    if not meta_path.is_file():
        return None
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    qr_path = sdir / "quality_report.json"
    qr = json.loads(qr_path.read_text(encoding="utf-8")) if qr_path.is_file() else None
    annotations = load_shadow_annotations(sdir)
    return {
        "session_id": session_id,
        "metadata": meta,
        "quality_report": qr,
        "annotations": annotations,
        "has_video": (sdir / "session.mp4").is_file(),
        "annotation_categories": list(ANNOTATION_CATEGORIES),
    }


def load_shadow_samples(
    sessions_root: Path,
    session_id: str,
    *,
    offset: int = 0,
    limit: int = 2000,
) -> dict[str, Any] | None:
    """Load Shadow Mode predictions & aligned human commands with int64 timestamps as strings."""
    validate_shadow_session_id(session_id)
    sdir = (Path(sessions_root) / session_id).resolve()
    if sdir.parent != Path(sessions_root).resolve() or not sdir.is_dir():
        return None
    pred_path = sdir / "predictions.parquet"
    if not pred_path.is_file():
        return {"session_id": session_id, "total": 0, "offset": offset, "limit": limit, "samples": []}

    tbl = pq.read_table(pred_path)
    total = tbl.num_rows
    off = max(0, int(offset))
    lim = max(1, min(10000, int(limit)))
    sliced = tbl.slice(off, lim)
    rows = sliced.to_pylist()
    base_ns = int(tbl.column("capture_timestamp_ns")[0].as_py()) if total > 0 else 0

    serialized: list[dict[str, Any]] = []
    for r in rows:
        cap_ns = int(r["capture_timestamp_ns"])
        serialized.append(
            {
                "prediction_id": int(r["prediction_id"]),
                "frame_id": int(r["frame_id"]),
                "elapsed_s": round((cap_ns - base_ns) / 1e9, 4),
                "capture_timestamp_ns": str(cap_ns),
                "inference_start_ns": str(int(r["inference_start_ns"])),
                "inference_end_ns": str(int(r["inference_end_ns"])),
                "prediction_available_ns": str(int(r["prediction_available_ns"])),
                "pred": {
                    "throttle": r["pred_throttle"],
                    "yaw": r["pred_yaw"],
                    "pitch": r["pred_pitch"],
                    "roll": r["pred_roll"],
                },
                "human_causal": {
                    "action_id": r["human_causal_action_id"],
                    "timestamp_ns": None if r["human_causal_timestamp_ns"] is None else str(int(r["human_causal_timestamp_ns"])),
                    "delta_ms": None if r["human_causal_delta_ns"] is None else round(int(r["human_causal_delta_ns"]) / 1e6, 3),
                    "throttle": r["human_causal_throttle"],
                    "yaw": r["human_causal_yaw"],
                    "pitch": r["human_causal_pitch"],
                    "roll": r["human_causal_roll"],
                },
                "human_operational": {
                    "action_id": r["human_operational_action_id"],
                    "timestamp_ns": None if r["human_operational_timestamp_ns"] is None else str(int(r["human_operational_timestamp_ns"])),
                    "delta_ms": None if r["human_operational_delta_ns"] is None else round(int(r["human_operational_delta_ns"]) / 1e6, 3),
                    "throttle": r["human_operational_throttle"],
                    "yaw": r["human_operational_yaw"],
                    "pitch": r["human_operational_pitch"],
                    "roll": r["human_operational_roll"],
                },
                "latency_e2e_ms": r["latency_e2e_ms"],
                "frame_age_ms": r["frame_age_ms"],
                "valid": bool(r["valid"]),
                "causal_valid": bool(r["causal_valid"]),
                "operational_valid": bool(r["operational_valid"]),
                "invalid_reason": r["invalid_reason"],
            }
        )
    return {
        "session_id": session_id,
        "total": total,
        "offset": off,
        "limit": lim,
        "first_capture_ns": str(base_ns),
        "samples": serialized,
    }
