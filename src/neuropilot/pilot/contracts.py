"""Data contracts, safety invariants, and annotation taxonomy for E06-I1 / E06-I2."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any

import numpy as np

from neuropilot.bc.config import TARGET_ORDER, TARGET_RANGES

SHADOW_MODE_BANNER = "SHADOW MODE — NO AUTONOMOUS CONTROL"
NO_ACTUATION_POLICY = "observation_and_inference_only"

# Initial engineering targets (Section 6.7 — engineering criteria, NOT proven autonomy results)
INITIAL_ENGINEERING_TARGETS: dict[str, Any] = {
    "nominal_hz": 20.0,
    "min_effective_hz": 19.0,
    "nominal_period_ms": 50.0,
    "max_e2e_p95_ms": 50.0,
    "max_causality_violations": 0,
    "max_invalid_commands": 0,
    "max_unbounded_queue_growth": 0,
    "max_simulator_commands_sent": 0,
}

# Manual behavioral annotation categories (Section 9 — human annotations, NOT automatic telemetry)
ANNOTATION_CATEGORIES: tuple[str, ...] = (
    "Decolagem",
    "Sustentação",
    "Subida",
    "Descida",
    "Deslocamento frontal",
    "Curva",
    "Correção de pitch",
    "Correção de roll",
    "Correção de yaw",
    "Aproximação de obstáculo",
    "Travessia de obstáculo",
    "Recuperação",
    "Pouso",
    "Colisão observada",
    "Divergência relevante entre humano e modelo",
    "Outros",
)

# Official candidate ordering from E05-I7 Addendum
PRIORITY_RUN_IDS: dict[str, tuple[str, str, str]] = {
    "bc01_v3_full_seed42": ("BC-01 V3", "priority", "Menor MAE visual no Test Freestyle (conservador)"),
    "bc01_v5b_tanh_seed42": ("BC-01 V5-B", "priority", "Maior Event F1 (±150 ms) no Test Freestyle e OOD"),
    "bc01_v5a_scale_seed42": ("BC-01 V5-A", "alternative", "Menor FAR nas partições protegidas (throttle normalizado sigmoid)"),
    "bc01_v4c_combined_seed42": ("BC-01 V4-C", "alternative", "Menor Active-MAE e maior Active F1 (alta saturação de throttle)"),
    "bc03_mobilenetv3_seed42": ("BC-03 MobileNetV3", "alternative", "Menor MAE na faixa intermediária de throttle no Test Freestyle"),
}


class PilotSafetyError(RuntimeError):
    """Raised when a mandatory safety or inference contract invariant is violated."""


@dataclass(frozen=True)
class PhysicalCommand:
    """Validated 4-axis flight command in physical scale: throttle [0, 1], yaw/pitch/roll [-1, 1].

    Note: throttle = 0.5 is purely the statistical midpoint of [0, 1] and does NOT guarantee
    hover or constant altitude in the simulator.
    """

    throttle: float
    yaw: float
    pitch: float
    roll: float

    def __post_init__(self) -> None:
        vals = (self.throttle, self.yaw, self.pitch, self.roll)
        for name, val in zip(TARGET_ORDER, vals):
            if not isinstance(val, (int, float, np.floating)) or not math.isfinite(float(val)):
                raise PilotSafetyError(f"Non-finite command value on '{name}': {val!r}")
            lo, hi = TARGET_RANGES[name]
            if not (lo - 1e-6 <= float(val) <= hi + 1e-6):
                raise PilotSafetyError(
                    f"Command '{name}'={val!r} out of physical bounds [{lo}, {hi}]."
                )

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (float(self.throttle), float(self.yaw), float(self.pitch), float(self.roll))

    def to_dict(self) -> dict[str, float]:
        return {
            "throttle": float(self.throttle),
            "yaw": float(self.yaw),
            "pitch": float(self.pitch),
            "roll": float(self.roll),
        }

    @classmethod
    def from_array(cls, arr: np.ndarray) -> "PhysicalCommand":
        flat = np.asarray(arr, dtype=np.float64).reshape(-1)
        if flat.shape[0] != 4:
            raise PilotSafetyError(f"Expected 4 command values, got shape {arr.shape}.")
        return cls(
            throttle=float(flat[0]),
            yaw=float(flat[1]),
            pitch=float(flat[2]),
            roll=float(flat[3]),
        )


@dataclass(frozen=True)
class CapturedFrame:
    """Single captured RGB frame with monotonic timestamps and staleness/drop telemetry."""

    frame_id: int
    capture_ns: int
    available_ns: int
    rgb_uint8: np.ndarray
    width: int
    height: int
    dropped_before: int = 0
    repeated: bool = False
    valid: bool = True
    invalid_reason: str | None = None


@dataclass(frozen=True)
class HumanActionSample:
    """Calibrated human controller state on CLOCK_MONOTONIC."""

    action_id: int
    timestamp_ns: int
    received_ns: int
    throttle: float | None
    yaw: float | None
    pitch: float | None
    roll: float | None
    valid: bool = True
    invalid_reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "action_id": int(self.action_id),
            "timestamp_ns": str(int(self.timestamp_ns)),
            "received_ns": str(int(self.received_ns)),
            "throttle": self.throttle,
            "yaw": self.yaw,
            "pitch": self.pitch,
            "roll": self.roll,
            "valid": bool(self.valid),
            "invalid_reason": self.invalid_reason,
        }


@dataclass(frozen=True)
class InferenceOutput:
    """Result of one batch-size-1 inference step with full stage-level timing breakdown."""

    command: PhysicalCommand | None
    inference_start_ns: int
    inference_end_ns: int
    prediction_available_ns: int
    preprocess_ms: float
    h2d_ms: float
    inference_ms: float
    postprocess_ms: float
    total_ms: float
    precision: str
    device: str
    valid: bool = True
    invalid_reason: str | None = None


@dataclass(frozen=True)
class CheckpointDescriptor:
    """Serializable catalog descriptor for an official verified BC checkpoint."""

    checkpoint_id: str
    label: str
    priority_tier: str
    notes: str
    experiment_id: str
    run_id: str
    architecture: str
    checkpoint_relpath: str
    checkpoint_sha256: str
    checkpoint_bytes: int
    best_epoch: int
    seed: int
    sequence_length: int
    target_hz: int
    input_height: int
    input_width: int
    normalization_policy: str
    normalization: dict[str, Any]
    inference_contract: dict[str, Any]
    snapshot_id: str
    snapshot_manifest_digest: str
    offline_metrics: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class ShadowAnnotation:
    """Manual behavioral annotation authored by the researcher on a Shadow Mode session."""

    annotation_id: str
    category: str
    start_ns: int
    end_ns: int
    start_s: float
    end_s: float
    note: str
    created_at_utc: str

    def __post_init__(self) -> None:
        if self.category not in ANNOTATION_CATEGORIES:
            raise ValueError(f"Unsupported annotation category: {self.category!r}")
        if self.end_ns < self.start_ns:
            raise ValueError("Annotation end_ns must be >= start_ns.")

    def to_json_dict(self) -> dict[str, Any]:
        return {
            "annotation_id": self.annotation_id,
            "category": self.category,
            "start_ns": str(int(self.start_ns)),
            "end_ns": str(int(self.end_ns)),
            "start_s": round(float(self.start_s), 3),
            "end_s": round(float(self.end_s), 3),
            "note": self.note,
            "created_at_utc": self.created_at_utc,
        }
