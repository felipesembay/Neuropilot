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
