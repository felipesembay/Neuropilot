from typing import Literal

from pydantic import BaseModel


class Session(BaseModel):
    session_id: str
    schema_version: str | None
    legacy: bool
    started_at: str | None
    session_status: str
    technical_status: Literal["approved", "rejected", "unknown"]
    semantic_review: Literal["pending", "approved", "invalid_annotations", "unknown"]
    eligible_for_training: bool
    frames: int | None
    training_candidates: int | None
    eligible_frames: int
    duration_s: float | None
    storage_bytes: int
    rejection_reasons: list[str]


class Details(Session):
    resolution: str | None
    effective_fps: float | None
    temporal_valid: int | None
    excluded: int | None
    actions: int | None
    feedback: int | None


class ReplayManifest(BaseModel):
    revision: str
    count: int
    time_base: tuple[int, int] | None = None
    first: str | None = None
    last: str | None = None
    reason: str | None = None


class FeedbackEvent(BaseModel):
    session_id: str
    feedback_id: str
    feedback_timestamp_ns: str
    received_ns: str
    event_type: int
    event_code: int
    event_value: int
    effect_id: int | None


class ReplaySample(BaseModel):
    session_id: str
    frame_id: str
    pts_ns: str
    capture_ns: str
    action_id: str | None
    action_ns: str | None
    delta_ns: str | None
    control_age_ms: float | None
    conversion_uncertainty_ns: str
    clock_reliable: bool
    duplicate_frame: bool
    gap_detected: bool
    event_received_after_frame: bool
    valid: bool
    invalid_reason: str | None
    throttle: float | None
    yaw: float | None
    pitch: float | None
    roll: float | None
    events: list[FeedbackEvent]
    open_interval: bool = False


class ReplayPage(BaseModel):
    feedback: Literal["captured_events", "available_no_events", "unavailable", "compromised"]
    rows: list[ReplaySample]
