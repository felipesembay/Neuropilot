"""Configurações e contratos de calibração do Data Recorder."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import math
from pathlib import Path

from evdev import ecodes

SCHEMA_VERSION = "1.4"
EDIT_SCHEMA_VERSION = "1.5"  # sessão editada fisicamente (DATASET.md, seção 12)
CURRENT_SCHEMAS = (SCHEMA_VERSION, EDIT_SCHEMA_VERSION)

# Máximos contratuais (DATASET.md 1.1, 7.2): configurações podem ser mais restritivas, nunca mais largas.
CONTRACT_MAX_CONVERSION_UNCERTAINTY_NS = 2_000_000
CONTRACT_MAX_EXTRAPOLATION_NS = 5_000_000_000
CONTRACT_MAX_GRADUAL_DRIFT_PPM = 100


def validate_clock_limits(
    *,
    max_interpolation_gap_ns: int,
    max_extrapolation_ns: int,
    max_conversion_uncertainty_ns: int,
) -> None:
    values = {
        "max_interpolation_gap_ns": max_interpolation_gap_ns,
        "max_extrapolation_ns": max_extrapolation_ns,
        "max_conversion_uncertainty_ns": max_conversion_uncertainty_ns,
    }
    for name, value in values.items():
        # Exige int: float/NaN escapariam das comparações de limite.
        if type(value) is not int or value <= 0:
            raise ValueError(f"{name} deve ser inteiro positivo: {value!r}")
    if max_extrapolation_ns > CONTRACT_MAX_EXTRAPOLATION_NS:
        raise ValueError("max_extrapolation_ns excede o máximo contratual de 5 s.")
    if max_conversion_uncertainty_ns > CONTRACT_MAX_CONVERSION_UNCERTAINTY_NS:
        raise ValueError("max_conversion_uncertainty_ns excede o máximo contratual de 2 ms.")

def validate_max_gradual_drift_ppm(value: int) -> None:
    # Exige int (bool não é aceito): NaN, infinito e negativo corromperiam a incerteza.
    if type(value) is not int or not 0 <= value <= CONTRACT_MAX_GRADUAL_DRIFT_PPM:
        raise ValueError(
            f"max_gradual_drift_ppm deve ser inteiro entre 0 e "
            f"{CONTRACT_MAX_GRADUAL_DRIFT_PPM}: {value!r}"
        )


def validate_unmodeled_slew_ppm(value: int) -> None:
    if type(value) is not int or value < 0:
        raise ValueError(f"unmodeled_slew_ppm deve ser inteiro não negativo: {value!r}")


# Convenções validadas nas Etapas 01 e 02 para o ThrustMaster XB1 Classic Controller
DEFAULT_CONTROLLER_NAME = "ThrustMaster XB1 Classic Controller"
DEFAULT_CONTROLLER_VENDOR = 0x24C6
DEFAULT_CONTROLLER_PRODUCT = 0x581A

RAW_MIN = -32768
RAW_MAX = 32767

FLIGHT_AXES: dict[str, int] = {
    "throttle": ecodes.ABS_Y,
    "yaw": ecodes.ABS_X,
    "pitch": ecodes.ABS_RY,
    "roll": ecodes.ABS_RX,
}

# Dispositivos virtuais que devem ser explicitamente rejeitados na captura física
DEFAULT_REJECTED_NAME_SUBSTRINGS: tuple[str, ...] = (
    "neuropilot",
    "virtual",
    "x-box 360 pad",
    "xbox 360 pad",
)
DEFAULT_REJECTED_VENDOR_PRODUCTS: tuple[tuple[int, int], ...] = (
    (0x0001, 0x0001),  # NeuroPilot FPV uinput
    (0x28DE, 0x11FF),  # Microsoft X-Box 360 pad virtual do Steam
)


@dataclass(frozen=True)
class AxisCalibration:
    """Parâmetros de calibração de um eixo físico."""

    axis_name: str
    ecode: int
    min_raw: int = RAW_MIN
    max_raw: int = RAW_MAX
    rest_raw: int = 0
    inverted: bool = False
    unipolar: bool = False
    deadzone: float = 0.0

    def __post_init__(self) -> None:
        if self.min_raw >= self.max_raw:
            raise ValueError(f"Limites inválidos para {self.axis_name}: {self.min_raw} >= {self.max_raw}")
        if not (self.min_raw <= self.rest_raw <= self.max_raw):
            raise ValueError(
                f"Posição de repouso fora dos limites para {self.axis_name}: "
                f"{self.rest_raw} não pertence a [{self.min_raw}, {self.max_raw}]"
            )
        if self.deadzone != 0.0:
            raise ValueError("Deadzone destrutiva não é permitida na captura bruta (deve ser 0.0).")

    def normalize(self, raw: int) -> float:
        """Converte valor bruto para [0, 1] (unipolar) ou [-1, 1] (bipolar) sem alterar raw."""
        if self.unipolar:
            # Throttle: rest_raw=32767 -> 0.0, outro extremo (-32768) -> 1.0 (quando inverted=True)
            low_end = self.max_raw if self.inverted else self.min_raw
            high_end = self.min_raw if self.inverted else self.max_raw
            norm = (raw - low_end) / (high_end - low_end)
            return float(max(0.0, min(1.0, norm)))

        if raw == self.rest_raw:
            signed = 0.0
        elif raw > self.rest_raw:
            denom = self.max_raw - self.rest_raw
            signed = 1.0 if denom == 0 else (raw - self.rest_raw) / denom
        else:
            denom = self.rest_raw - self.min_raw
            signed = -1.0 if denom == 0 else (raw - self.rest_raw) / denom

        if self.inverted:
            signed = -signed
        return float(max(-1.0, min(1.0, signed)))


@dataclass(frozen=True)
class ControllerCalibration:
    """Conjunto completo de calibração dos quatro eixos de voo."""

    throttle: AxisCalibration = field(
        default_factory=lambda: AxisCalibration(
            axis_name="throttle",
            ecode=ecodes.ABS_Y,
            min_raw=RAW_MIN,
            max_raw=RAW_MAX,
            rest_raw=RAW_MAX,  # 32767 = throttle mínimo (0.0)
            inverted=True,     # -32768 = throttle máximo (1.0)
            unipolar=True,
        )
    )
    yaw: AxisCalibration = field(
        default_factory=lambda: AxisCalibration(
            axis_name="yaw",
            ecode=ecodes.ABS_X,
            min_raw=RAW_MIN,
            max_raw=RAW_MAX,
            rest_raw=120,      # Centro medido na Etapa 01
            inverted=False,    # + direita
            unipolar=False,
        )
    )
    pitch: AxisCalibration = field(
        default_factory=lambda: AxisCalibration(
            axis_name="pitch",
            ecode=ecodes.ABS_RY,
            min_raw=RAW_MIN,
            max_raw=RAW_MAX,
            rest_raw=-1,       # Centro medido na Etapa 01
            inverted=True,     # -32768 (frente/nariz baixo) -> +1.0
            unipolar=False,
        )
    )
    roll: AxisCalibration = field(
        default_factory=lambda: AxisCalibration(
            axis_name="roll",
            ecode=ecodes.ABS_RX,
            min_raw=RAW_MIN,
            max_raw=RAW_MAX,
            rest_raw=-557,     # Centro medido na Etapa 01
            inverted=False,    # + direita
            unipolar=False,
        )
    )
    source: str = "etapa01_02_validated_defaults"

    def axes_map(self) -> dict[str, AxisCalibration]:
        return {
            "throttle": self.throttle,
            "yaw": self.yaw,
            "pitch": self.pitch,
            "roll": self.roll,
        }

    def normalize_all(self, raw_axes: dict[str, int]) -> dict[str, float]:
        return {
            name: cal.normalize(raw_axes[name])
            for name, cal in self.axes_map().items()
        }

    def to_metadata_dict(self) -> dict:
        axes_meta = {}
        for name, cal in self.axes_map().items():
            d = asdict(cal)
            d["ecode_name"] = ecodes.ABS.get(cal.ecode, str(cal.ecode))
            axes_meta[name] = d
        return {
            "source": self.source,
            "axes": axes_meta,
        }


@dataclass(frozen=True)
class ControllerIdentity:
    """Critérios de identificação do controle físico ThrustMaster."""

    name: str = DEFAULT_CONTROLLER_NAME
    vendor: int = DEFAULT_CONTROLLER_VENDOR
    product: int = DEFAULT_CONTROLLER_PRODUCT
    required_abs_codes: tuple[int, ...] = (
        ecodes.ABS_Y,
        ecodes.ABS_X,
        ecodes.ABS_RY,
        ecodes.ABS_RX,
    )
    rejected_name_substrings: tuple[str, ...] = DEFAULT_REJECTED_NAME_SUBSTRINGS
    rejected_vendor_products: tuple[tuple[int, int], ...] = DEFAULT_REJECTED_VENDOR_PRODUCTS


@dataclass(frozen=True)
class ControllerConfig:
    """Configuração de captura do controle físico."""

    identity: ControllerIdentity = field(default_factory=ControllerIdentity)
    calibration: ControllerCalibration = field(default_factory=ControllerCalibration)
    snapshot_hz: int = 120
    queue_maxsize: int = 16384
    max_critical_records: int = 256
    feedback_queue_maxsize: int = 4096
    session_id: str = "unnamed_session"

    def __post_init__(self) -> None:
        if self.snapshot_hz <= 0:
            raise ValueError("snapshot_hz deve ser positivo.")
        if self.queue_maxsize <= 0:
            raise ValueError("queue_maxsize deve ser positivo.")
        if self.max_critical_records <= 0:
            raise ValueError("max_critical_records deve ser positivo.")


class SessionState(str, Enum):
    """Estados explícitos do ciclo de vida de uma sessão de captura (I4)."""

    RECORDING = "recording"
    PROCESSING = "processing"
    VALIDATING = "validating"
    COMPLETED = "completed"
    REJECTED = "rejected"
    INTERRUPTED = "interrupted"
    FAILED = "failed"


@dataclass(frozen=True)
class WindowRegion:
    """Região de captura X11 resolvida dinamicamente ou configurada explicitamente."""

    x: int
    y: int
    width: int
    height: int
    display: str = ":1"
    window_id: int | None = None
    window_name: str | None = None
    monitor_name: str | None = None
    source: str = "explicit"

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError(f"Dimensões inválidas da região: {self.width}x{self.height}")
        if self.x < 0 or self.y < 0:
            raise ValueError(f"Coordenadas negativas inválidas: +{self.x},{self.y}")

    def to_metadata_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class VideoConfig:
    """Parâmetros de captura de vídeo validados em I1 (candidato para I4-B)."""

    width: int = 1920
    height: int = 1080
    target_fps: int = 60
    codec: str = "h264"
    encoder: str = "h264_nvenc"
    preset: str = "p2"
    tune: str = "ll"
    bframes: int = 0
    gop_size: int = 60
    thread_queue_size: int = 64
    rate_control: str = "vbr"
    cq: int = 21
    pix_fmt: str = "yuv420p"
    fps_mode: str = "passthrough"
    enc_time_base: str = "-1"
    video_track_timescale: int = 1_000_000
    fragmented_mp4: bool = True
    draw_mouse: bool = False
    max_pts_match_error_us: int = 10

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError("Resolução de vídeo deve ser positiva.")
        if self.target_fps <= 0:
            raise ValueError("target_fps deve ser positivo.")
        if self.thread_queue_size <= 0:
            raise ValueError("thread_queue_size deve ser positivo.")
        if self.max_pts_match_error_us < 0:
            raise ValueError("max_pts_match_error_us não pode ser negativo.")

    def to_metadata_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class StorageConfig:
    """Política de armazenamento, limites de espaço em disco e escrita em lotes (I4)."""

    sessions_root: str = "data/sessions"
    min_free_start_gib: float = 10.0
    min_free_stop_gib: float = 5.0
    estimated_mb_per_min: float = 350.0  # teste02 mediu ~265; orientativa, não garantia
    parquet_batch_size: int = 2048

    def __post_init__(self) -> None:
        if self.min_free_start_gib <= 0 or self.min_free_stop_gib <= 0:
            raise ValueError("Limites mínimos de espaço em disco devem ser positivos.")
        if self.min_free_stop_gib > self.min_free_start_gib:
            raise ValueError("min_free_stop_gib não pode exceder min_free_start_gib.")
        if self.parquet_batch_size <= 0:
            raise ValueError("parquet_batch_size deve ser positivo.")

    def estimate_required_gib(self, duration_s: float | None) -> float | None:
        """Estimativa conservadora orientativa para sessões com duração conhecida."""
        if duration_s is None or duration_s <= 0:
            return None
        mb = (duration_s / 60.0) * self.estimated_mb_per_min
        return round(mb / 1024.0, 4)


@dataclass(frozen=True)
class ClockSamplingConfig:
    """Configuração de amostragem e limites do ClockMapper (I4-A / I4-B)."""

    sample_hz: float = 1.0
    max_interpolation_gap_ns: int = 5_000_000_000      # 5 s
    max_extrapolation_ns: int = 5_000_000_000          # 5 s
    bracket_warn_ns: int = 500_000                     # 0,5 ms
    bracket_invalid_ns: int = 2_000_000                # 2,0 ms
    offset_warn_ns: int = 1_000_000                    # 1,0 ms
    offset_invalid_ns: int = 2_000_000                 # 2,0 ms
    max_conversion_uncertainty_ns: int = 2_000_000     # 2,0 ms
    max_gradual_drift_ppm: int = 100

    def __post_init__(self) -> None:
        if self.sample_hz < 1.0:
            raise ValueError("sample_hz deve ser >= 1.0 Hz.")
        validate_clock_limits(
            max_interpolation_gap_ns=self.max_interpolation_gap_ns,
            max_extrapolation_ns=self.max_extrapolation_ns,
            max_conversion_uncertainty_ns=self.max_conversion_uncertainty_ns,
        )
        validate_max_gradual_drift_ppm(self.max_gradual_drift_ppm)


# Limites de produção. Configurações podem endurecer, nunca afrouxar (como em DATASET 7.2).
PRODUCTION_BOUNDS: dict[str, tuple[float, float]] = {
    "min_effective_fps": (57.0, math.inf),
    "max_interval_p95_ms": (0.0, 20.0),
    "max_interval_p99_ms": (0.0, 25.0),
    "max_frame_gap_ms": (0.0, 100.0),
    "local_window_s": (1.0, 1.0),
    "min_window_fps": (54.0, math.inf),
    "min_snapshot_hz": (118.0, math.inf),
    "max_jitter_p95_ms": (0.0, 2.0),
    "max_jitter_p99_ms": (0.0, 5.0),
    "max_missed_deadlines_pct": (0.0, 1.0),
    "max_latency_p95_ms": (0.0, 5.0),
    "max_latency_p99_ms": (0.0, 10.0),
    "max_invalid_ratio": (0.0, 0.01),
}


@dataclass(frozen=True)
class ValidationConfig:
    """Critérios operacionais preliminares de elegibilidade (I4-D), para alvo de 60 FPS."""

    target_fps: int = 60
    min_effective_fps: float = 57.0
    max_interval_p95_ms: float = 20.0
    max_interval_p99_ms: float = 25.0
    max_frame_gap_ms: float = 100.0
    local_window_s: float = 1.0
    min_window_fps: float = 54.0
    min_snapshot_hz: float = 118.0
    max_jitter_p95_ms: float = 2.0
    max_jitter_p99_ms: float = 5.0
    max_missed_deadlines_pct: float = 1.0
    max_latency_p95_ms: float = 5.0
    max_latency_p99_ms: float = 10.0
    max_invalid_ratio: float = 0.01
    restart_button_code: int = ecodes.BTN_WEST

    def __post_init__(self) -> None:
        for name, value in asdict(self).items():
            if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
                raise ValueError(f"{name} deve ser número finito não negativo: {value!r}")
        if type(self.target_fps) is not int or self.target_fps != 60:
            raise ValueError("Limites definidos somente para target_fps=60.")
        if type(self.restart_button_code) is not int:
            raise ValueError("restart_button_code deve ser inteiro.")
        if self.max_invalid_ratio > 1:
            raise ValueError("max_invalid_ratio deve estar em [0, 1].")
        if self.local_window_s <= 0:
            raise ValueError("local_window_s deve ser positivo.")
        for name, (low, high) in PRODUCTION_BOUNDS.items():
            if not low <= getattr(self, name) <= high:
                raise ValueError(f"{name} afrouxa o limite de produção: {getattr(self, name)!r}")


@dataclass(frozen=True)
class SessionPaths:
    """Caminhos oficiais (DATASET.md v1.1) e temporários de uma sessão."""

    session_dir: Path

    @property
    def video(self) -> Path:
        return self.session_dir / "session.mp4"

    @property
    def frames(self) -> Path:
        return self.session_dir / "frames.parquet"

    @property
    def actions(self) -> Path:
        return self.session_dir / "actions.parquet"

    @property
    def dataset(self) -> Path:
        return self.session_dir / "dataset.parquet"

    @property
    def actions_journal(self) -> Path:
        return self.session_dir / "actions.jsonl"

    @property
    def clock_samples(self) -> Path:
        return self.session_dir / "clock_samples.jsonl"

    @property
    def feedback(self) -> Path:
        return self.session_dir / "feedback.parquet"

    @property
    def metadata(self) -> Path:
        return self.session_dir / "metadata.json"

    @property
    def quality_report(self) -> Path:
        return self.session_dir / "quality_report.json"

    @property
    def recorder_log(self) -> Path:
        return self.session_dir / "recorder.log"

    @property
    def capture_evidence(self) -> Path:
        return self.session_dir / "capture_evidence.json"

    @property
    def annotations(self) -> Path:
        return self.session_dir / "annotations.jsonl"

    @property
    def rejection(self) -> Path:
        return self.session_dir / "rejection.json"

    @property
    def showinfo_raw(self) -> Path:
        return self.session_dir / "_showinfo_frames.jsonl"

    @property
    def edit_manifest(self) -> Path:
        return self.session_dir / "edit_manifest.json"

    @staticmethod
    def temp_path(target: Path) -> Path:
        return target.with_name(f".{target.name}.tmp")


@dataclass(frozen=True)
class RecorderConfig:
    """Configuração agregada para as fases A e B do Data Recorder (I4)."""

    session_id: str = "unnamed_session"
    video: VideoConfig = field(default_factory=VideoConfig)
    controller: ControllerConfig = field(default_factory=ControllerConfig)
    clock: ClockSamplingConfig = field(default_factory=ClockSamplingConfig)
    storage: StorageConfig = field(default_factory=StorageConfig)
    validation: ValidationConfig = field(default_factory=ValidationConfig)
    countdown_s: int = 5
    duration_s: float | None = None
    schema_version: str = SCHEMA_VERSION
