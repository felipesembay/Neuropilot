"""Configuration loader for E06-I1 Real-Time Inference & E06-I2 Shadow Mode."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any

from neuropilot.pilot.contracts import PilotSafetyError

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PILOT_CONFIG = REPO_ROOT / "configs" / "pilot" / "shadow_default.json"


@dataclass(frozen=True)
class ShadowRuntimeConfig:
    """Validated runtime configuration strictly enforcing Shadow Mode (no actuation)."""

    config_version: str = "1.0"
    mode: str = "shadow_only"
    actuation_enabled: bool = False
    shadow_sessions_root: str = "data/shadow_sessions"
    models_root: str = "models/behavioral_cloning"
    experiments_root: str = "experiments/behavioral_cloning"
    controller_config_path: str = "configs/recorder_default.json"
    default_checkpoint_id: str = "bc01_v5b_tanh_seed42"
    device: str = "auto"
    precision: str = "fp32"
    target_hz: int = 20
    warmup_iterations: int = 10
    stale_frame_threshold_ms: float = 150.0
    capture_queue_maxsize: int = 2
    writer_queue_maxsize: int = 512
    record_video: bool = True
    ui_preview_hz: float = 5.0

    def __post_init__(self) -> None:
        if self.mode != "shadow_only" or self.actuation_enabled is not False:
            raise PilotSafetyError(
                "E06-I1/E06-I2 strictly forbids autonomous actuation: "
                "mode must be 'shadow_only' and actuation_enabled must be False."
            )
        if self.device not in ("auto", "cuda", "cpu"):
            raise ValueError(f"Unsupported device: {self.device!r}")
        if self.precision not in ("fp32", "fp16_amp"):
            raise ValueError(f"Unsupported precision: {self.precision!r}")
        if self.target_hz <= 0 or self.target_hz > 60:
            raise ValueError(f"target_hz must be in (0, 60], got {self.target_hz}")
        if self.capture_queue_maxsize < 1 or self.capture_queue_maxsize > 16:
            raise ValueError(f"capture_queue_maxsize must be in [1, 16], got {self.capture_queue_maxsize}")
        if self.writer_queue_maxsize < 8 or self.writer_queue_maxsize > 8192:
            raise ValueError(f"writer_queue_maxsize must be in [8, 8192], got {self.writer_queue_maxsize}")
        if self.stale_frame_threshold_ms <= 0:
            raise ValueError("stale_frame_threshold_ms must be positive.")
        if self.ui_preview_hz <= 0 or self.ui_preview_hz > self.target_hz:
            raise ValueError("ui_preview_hz must be in (0, target_hz].")

    def resolve_path(self, rel_or_abs: str, *, base_root: Path = REPO_ROOT) -> Path:
        p = Path(rel_or_abs)
        return p.resolve() if p.is_absolute() else (base_root / p).resolve()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_shadow_config(path: Path | None = None) -> ShadowRuntimeConfig:
    cfg_path = Path(path) if path is not None else DEFAULT_PILOT_CONFIG
    raw = json.loads(cfg_path.read_text(encoding="utf-8"))
    allowed = {f.name for f in ShadowRuntimeConfig.__dataclass_fields__.values()}
    unknown = set(raw.keys()) - allowed
    if unknown:
        raise ValueError(f"Unknown keys in pilot config {cfg_path}: {sorted(unknown)}")
    return ShadowRuntimeConfig(**raw)
