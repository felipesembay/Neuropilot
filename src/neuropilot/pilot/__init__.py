"""NeuroPilot E06-I1 (Real-Time Inference Engine) & E06-I2 (Shadow Mode).

STRICT SAFETY INVARIANT:
This package performs observation, inference, telemetry, and Shadow Mode logging ONLY.
It NEVER creates virtual input devices, NEVER writes to `/dev/uinput`, and NEVER sends
commands to the FPV simulator.
"""

from neuropilot.pilot.config import DEFAULT_PILOT_CONFIG, ShadowRuntimeConfig, load_shadow_config
from neuropilot.pilot.contracts import (
    ANNOTATION_CATEGORIES,
    INITIAL_ENGINEERING_TARGETS,
    NO_ACTUATION_POLICY,
    PRIORITY_RUN_IDS,
    SHADOW_MODE_BANNER,
    CapturedFrame,
    CheckpointDescriptor,
    HumanActionSample,
    InferenceOutput,
    PhysicalCommand,
    PilotSafetyError,
    ShadowAnnotation,
)
from neuropilot.pilot.inference import (
    EngineBenchmarkSummary,
    RealTimeInferenceEngine,
    compare_fp32_vs_fp16_equivalence,
)
from neuropilot.pilot.model_loader import (
    CheckpointTrustError,
    LoadedPilotModel,
    discover_checkpoints,
    inspect_checkpoint,
    load_validated_model,
    resolve_checkpoint_path,
)
from neuropilot.pilot.preprocessing import FramePreprocessor, PreprocessedInput
from neuropilot.pilot.session import (
    BoundedSessionWriter,
    ShadowSessionConflictError,
    ShadowSessionLock,
    add_shadow_annotation,
    compute_shadow_quality_report,
    default_shadow_session_id,
    delete_shadow_annotation,
    discover_shadow_sessions,
    load_shadow_annotations,
    load_shadow_samples,
    load_shadow_session_detail,
)
from neuropilot.pilot.shadow import ShadowModeRunner
from neuropilot.pilot.telemetry import TelemetryTracker

__all__ = [
    "ANNOTATION_CATEGORIES",
    "BoundedSessionWriter",
    "CapturedFrame",
    "CheckpointDescriptor",
    "CheckpointTrustError",
    "DEFAULT_PILOT_CONFIG",
    "EngineBenchmarkSummary",
    "FramePreprocessor",
    "HumanActionSample",
    "INITIAL_ENGINEERING_TARGETS",
    "InferenceOutput",
    "LoadedPilotModel",
    "NO_ACTUATION_POLICY",
    "PRIORITY_RUN_IDS",
    "PhysicalCommand",
    "PilotSafetyError",
    "PreprocessedInput",
    "RealTimeInferenceEngine",
    "SHADOW_MODE_BANNER",
    "ShadowAnnotation",
    "ShadowModeRunner",
    "ShadowRuntimeConfig",
    "ShadowSessionConflictError",
    "ShadowSessionLock",
    "TelemetryTracker",
    "add_shadow_annotation",
    "compare_fp32_vs_fp16_equivalence",
    "compute_shadow_quality_report",
    "default_shadow_session_id",
    "delete_shadow_annotation",
    "discover_checkpoints",
    "discover_shadow_sessions",
    "inspect_checkpoint",
    "load_shadow_annotations",
    "load_shadow_config",
    "load_shadow_samples",
    "load_shadow_session_detail",
    "load_validated_model",
    "resolve_checkpoint_path",
]
