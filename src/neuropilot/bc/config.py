"""Configuration contracts for Behavioral Cloning dataset preparation and loading."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any

TARGET_ORDER: tuple[str, ...] = ("throttle", "yaw", "pitch", "roll")
TARGET_RANGES: dict[str, tuple[float, float]] = {
    "throttle": (0.0, 1.0),
    "yaw": (-1.0, 1.0),
    "pitch": (-1.0, 1.0),
    "roll": (-1.0, 1.0),
}
AXIS_CENTERS: dict[str, float] = {
    "throttle": 0.5,
    "yaw": 0.0,
    "pitch": 0.0,
    "roll": 0.0,
}
AXIS_SPANS: dict[str, float] = {
    "throttle": 1.0,
    "yaw": 2.0,
    "pitch": 2.0,
    "roll": 2.0,
}
ACTIVE_THRESHOLD: float = 0.05
SUPPORTED_HZ: tuple[int, ...] = (60, 30, 20, 15, 10)
SUPPORTED_SEQ_LENGTHS: tuple[int, ...] = (1, 4, 8, 16)
EXPERIMENT_IDS: tuple[str, ...] = ("BC-00", "BC-01", "BC-02", "BC-03", "BC-04", "BC-05")
ACTIVE_SPLITS: tuple[str, ...] = ("train", "val", "test", "ood")
ALL_SPLITS: tuple[str, ...] = ("train", "val", "test", "ood", "excluded")
SUPPORTED_STORAGE_FORMATS: tuple[str, ...] = ("npy_uint8", "jpeg_q95")
ASPECT_RATIO_16_9 = 16.0 / 9.0


@dataclass(frozen=True)
class SplitConfig:
    """Explicit, non-overlapping session assignment by split."""

    train: tuple[str, ...]
    val: tuple[str, ...]
    test: tuple[str, ...]
    ood: tuple[str, ...] = ()
    excluded: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.train:
            raise ValueError("Split 'train' must contain at least one session.")
        seen: dict[str, str] = {}
        for split_name in ALL_SPLITS:
            sids = getattr(self, split_name)
            if len(set(sids)) != len(sids):
                raise ValueError(f"Duplicate session_id inside split '{split_name}': {sids}")
            for sid in sids:
                if not isinstance(sid, str) or not sid.strip():
                    raise ValueError(f"Invalid session_id in split '{split_name}': {sid!r}")
                if sid in seen:
                    raise ValueError(
                        f"Session leakage: '{sid}' appears in both '{seen[sid]}' and '{split_name}'."
                    )
                seen[sid] = split_name

    def active_pairs(self) -> list[tuple[str, str]]:
        """Return (split, session_id) for all active (non-excluded) splits in deterministic order."""
        pairs: list[tuple[str, str]] = []
        for split_name in ACTIVE_SPLITS:
            for sid in getattr(self, split_name):
                pairs.append((split_name, sid))
        return pairs

    def all_pairs(self) -> list[tuple[str, str]]:
        pairs: list[tuple[str, str]] = []
        for split_name in ALL_SPLITS:
            for sid in getattr(self, split_name):
                pairs.append((split_name, sid))
        return pairs

    def by_split(self, split_name: str) -> tuple[str, ...]:
        if split_name not in ALL_SPLITS:
            raise ValueError(f"Unknown split: {split_name!r}")
        return getattr(self, split_name)


@dataclass(frozen=True)
class PreprocessingConfig:
    """Image preprocessing parameters preserving 16:9 RGB geometry without v0 augmentations."""

    width: int = 224
    height: int = 126
    preserve_aspect_ratio: bool = True
    color_space: str = "RGB"
    storage_format: str = "npy_uint8"
    augmentations: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if type(self.width) is not int or type(self.height) is not int or self.width <= 0 or self.height <= 0:
            raise ValueError(f"Invalid image dimensions: {self.width}x{self.height}")
        if self.preserve_aspect_ratio:
            ratio = self.width / self.height
            if abs(ratio - ASPECT_RATIO_16_9) > 1e-3:
                raise ValueError(
                    f"Resolution {self.width}x{self.height} (ratio={ratio:.4f}) does not preserve 16:9."
                )
        if self.color_space != "RGB":
            raise ValueError(f"Only RGB color_space is supported, got {self.color_space!r}")
        if self.storage_format not in SUPPORTED_STORAGE_FORMATS:
            raise ValueError(
                f"Unsupported storage_format {self.storage_format!r}; expected {SUPPORTED_STORAGE_FORMATS}."
            )
        if self.augmentations:
            raise ValueError("Augmentations are disabled in v0 pipeline (must be empty).")


@dataclass(frozen=True)
class SamplingConfig:
    """Deterministic temporal sampling and sequence construction parameters."""

    target_hz: int = 20
    sequence_length: int = 1
    selection_rule: str = "nearest_grid_half_60hz_tolerance"
    allow_padding: bool = False

    def __post_init__(self) -> None:
        if type(self.target_hz) is not int or self.target_hz not in SUPPORTED_HZ:
            raise ValueError(f"target_hz={self.target_hz!r} not in supported {SUPPORTED_HZ}.")
        if type(self.sequence_length) is not int or self.sequence_length not in SUPPORTED_SEQ_LENGTHS:
            raise ValueError(
                f"sequence_length={self.sequence_length!r} not in supported {SUPPORTED_SEQ_LENGTHS}."
            )
        if self.selection_rule not in ("nearest_grid_half_60hz_tolerance", "strict_min_dt"):
            raise ValueError(f"Unsupported selection_rule: {self.selection_rule!r}")
        if self.allow_padding:
            raise ValueError("Synthetic sequence padding is forbidden in v0 (allow_padding must be False).")


@dataclass(frozen=True)
class DataLoaderConfig:
    """PyTorch DataLoader runtime defaults."""

    batch_size: int = 64
    num_workers: int = 4
    pin_memory: bool = True
    drop_last_train: bool = False
    shuffle_train: bool = True
    shuffle_eval: bool = False

    def __post_init__(self) -> None:
        if type(self.batch_size) is not int or self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive int, got {self.batch_size!r}")
        if type(self.num_workers) is not int or self.num_workers < 0:
            raise ValueError(f"num_workers must be non-negative int, got {self.num_workers!r}")
        if self.shuffle_eval:
            raise ValueError("Validation, test, and OOD splits must keep deterministic order (shuffle_eval=False).")


@dataclass(frozen=True)
class BCExperimentConfig:
    """Top-level reproducible Behavioral Cloning pipeline configuration."""

    config_version: str
    experiment_id: str
    experiment_name: str
    description: str
    sessions_root: str
    snapshots_root: str
    seed: int
    splits: SplitConfig
    session_maps: dict[str, str] = field(default_factory=dict)
    preprocessing: PreprocessingConfig = field(default_factory=PreprocessingConfig)
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    dataloader: DataLoaderConfig = field(default_factory=DataLoaderConfig)

    def __post_init__(self) -> None:
        if self.experiment_id not in EXPERIMENT_IDS:
            raise ValueError(f"experiment_id={self.experiment_id!r} not in {EXPERIMENT_IDS}.")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError(f"seed must be non-negative int, got {self.seed!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "config_version": self.config_version,
            "experiment_id": self.experiment_id,
            "experiment_name": self.experiment_name,
            "description": self.description,
            "sessions_root": self.sessions_root,
            "snapshots_root": self.snapshots_root,
            "seed": self.seed,
            "splits": {k: list(getattr(self.splits, k)) for k in ALL_SPLITS},
            "session_maps": dict(self.session_maps),
            "preprocessing": {
                **asdict(self.preprocessing),
                "augmentations": list(self.preprocessing.augmentations),
            },
            "sampling": asdict(self.sampling),
            "dataloader": asdict(self.dataloader),
        }


def load_config(path: Path) -> BCExperimentConfig:
    """Load and strictly validate a BC experiment configuration JSON file."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid BC config file: {path}")

    targets = raw.get("targets") or {}
    if targets:
        order = tuple(targets.get("order", TARGET_ORDER))
        if order != TARGET_ORDER:
            raise ValueError(f"Target order must be {TARGET_ORDER}, got {order}.")
        if targets.get("smooth_targets", False):
            raise ValueError("Target smoothing is forbidden (smooth_targets must be False).")

    sp = raw["splits"]
    splits = SplitConfig(
        train=tuple(sp.get("train", ())),
        val=tuple(sp.get("val", ())),
        test=tuple(sp.get("test", ())),
        ood=tuple(sp.get("ood", ())),
        excluded=tuple(sp.get("excluded", ())),
    )

    pp = raw.get("preprocessing") or {}
    preprocessing = PreprocessingConfig(
        width=int(pp.get("width", 224)),
        height=int(pp.get("height", 126)),
        preserve_aspect_ratio=bool(pp.get("preserve_aspect_ratio", True)),
        color_space=str(pp.get("color_space", "RGB")),
        storage_format=str(pp.get("storage_format", "npy_uint8")),
        augmentations=tuple(pp.get("augmentations", ())),
    )

    sm = raw.get("sampling") or {}
    sampling = SamplingConfig(
        target_hz=int(sm.get("target_hz", 20)),
        sequence_length=int(sm.get("sequence_length", 1)),
        selection_rule=str(sm.get("selection_rule", "nearest_grid_half_60hz_tolerance")),
        allow_padding=bool(sm.get("allow_padding", False)),
    )

    dl = raw.get("dataloader") or {}
    dataloader = DataLoaderConfig(
        batch_size=int(dl.get("batch_size", 64)),
        num_workers=int(dl.get("num_workers", 4)),
        pin_memory=bool(dl.get("pin_memory", True)),
        drop_last_train=bool(dl.get("drop_last_train", False)),
        shuffle_train=bool(dl.get("shuffle_train", True)),
        shuffle_eval=bool(dl.get("shuffle_eval", False)),
    )

    return BCExperimentConfig(
        config_version=str(raw.get("config_version", "1.0")),
        experiment_id=str(raw["experiment_id"]),
        experiment_name=str(raw["experiment_name"]),
        description=str(raw.get("description", "")),
        sessions_root=str(raw.get("sessions_root", "data/sessions")),
        snapshots_root=str(raw.get("snapshots_root", "data/bc_snapshots")),
        seed=int(raw.get("seed", 42)),
        splits=splits,
        session_maps=dict(raw.get("session_maps") or {}),
        preprocessing=preprocessing,
        sampling=sampling,
        dataloader=dataloader,
    )
