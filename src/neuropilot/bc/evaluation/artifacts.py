"""Standardized experiment run artifact writer for Behavioral Cloning (E05-I3+)."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from neuropilot.bc.config import TARGET_ORDER

PREDICTIONS_SCHEMA = pa.schema([
    ("regime", pa.string()),
    ("baseline_id", pa.string()),
    ("evaluation_scope", pa.string()),
    ("split", pa.string()),
    ("session_id", pa.string()),
    ("map", pa.string()),
    ("segment_id", pa.int32()),
    ("frame_id", pa.int64()),
    ("capture_ns", pa.int64()),
    ("y_true_throttle", pa.float32()),
    ("y_true_yaw", pa.float32()),
    ("y_true_pitch", pa.float32()),
    ("y_true_roll", pa.float32()),
    ("y_pred_throttle", pa.float32()),
    ("y_pred_yaw", pa.float32()),
    ("y_pred_pitch", pa.float32()),
    ("y_pred_roll", pa.float32()),
])

AXIS_CSV_COLUMNS = (
    "regime",
    "baseline_id",
    "evaluation_scope",
    "axis",
    "n_samples",
    "mae",
    "mse",
    "rmse",
    "bias",
    "r2",
    "pearson_r",
    "active_count",
    "active_mae",
    "active_rmse",
    "neutral_count",
    "neutral_mae",
    "direction_agreement",
    "direction_agreement_active",
    "nmae",
    "nrmse",
    "active_nmae",
    "active_nrmse",
)

SESSION_CSV_COLUMNS = (
    "regime",
    "baseline_id",
    "evaluation_scope",
    "session_id",
    "axis",
    "n_samples",
    "mae",
    "rmse",
    "bias",
    "r2",
    "pearson_r",
    "active_count",
    "active_mae",
    "active_rmse",
    "neutral_mae",
    "direction_agreement_active",
    "nmae",
    "nrmse",
)


def create_run_dir(experiments_root: Path, experiment_id: str, run_id: str) -> Path:
    """Create a unique, non-overwriting run directory under experiments/behavioral_cloning/<exp>/<run_id>."""
    run_dir = Path(experiments_root) / experiment_id / run_id
    if run_dir.exists():
        raise FileExistsError(
            f"Run directory already exists and will not be overwritten: {run_dir}"
        )
    run_dir.mkdir(parents=True, exist_ok=False)
    (run_dir / "plots").mkdir(parents=True, exist_ok=False)
    return run_dir


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_axis_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=AXIS_CSV_COLUMNS)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k) for k in AXIS_CSV_COLUMNS})


def write_session_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SESSION_CSV_COLUMNS)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k) for k in SESSION_CSV_COLUMNS})


def write_predictions_parquet(path: Path, rows: list[dict[str, Any]]) -> None:
    table = pa.Table.from_pylist(rows, schema=PREDICTIONS_SCHEMA)
    pq.write_table(table, path)


def flatten_metrics_for_csv(
    regime: str,
    baseline_id: str,
    evaluation_scope: str,
    metrics: dict[str, Any],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    axis_rows: list[dict[str, Any]] = []
    for ax in TARGET_ORDER:
        m = metrics["per_axis"][ax]
        axis_rows.append({
            "regime": regime,
            "baseline_id": baseline_id,
            "evaluation_scope": evaluation_scope,
            **m,
        })

    session_rows: list[dict[str, Any]] = []
    for sid, sm in metrics.get("by_session", {}).items():
        for ax in TARGET_ORDER:
            m = sm["per_axis"][ax]
            session_rows.append({
                "regime": regime,
                "baseline_id": baseline_id,
                "evaluation_scope": evaluation_scope,
                "session_id": sid,
                **m,
            })
    return axis_rows, session_rows
