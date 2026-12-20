"""Training configuration contract and JSON loader for Behavioral Cloning (E05-I4..I6)."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Any

from neuropilot.bc.config import EXPERIMENT_IDS, SUPPORTED_SEQ_LENGTHS, TARGET_ORDER
from neuropilot.bc.action_representation import ActionRepresentation
from neuropilot.bc.models.cnn import CompactCNNConfig
from neuropilot.bc.models.registry import (
    BCModelConfig,
    get_model_sequence_length,
    parse_model_config,
)
from neuropilot.bc.transforms import IMAGENET_NORMALIZATION_POLICIES

DEFAULT_SNAPSHOT_REL = "data/bc_snapshots/bc01_freestyle_first_v0_20hz_224x126_a831cd6e9249"


@dataclass(frozen=True)
class BCTrainingConfig:
    """Reproducible JSON-backed configuration for BC neural network training (BC-01..BC-05)."""

    config_version: str = "1.0"
    experiment_id: str = "BC-01"
    experiment_name: str = "bc01_compact_cnn_v1"
    regime: str = "full_train"
    description: str = ""
    snapshot_dir: str = DEFAULT_SNAPSHOT_REL
    sessions_root: str = "data/sessions"
    models_root: str = "models/behavioral_cloning"
    experiments_root: str = "experiments/behavioral_cloning"
    exclude_train_sessions: tuple[str, ...] = ()
    normalization_policy: str = "official_snapshot_full_train"
    sequence_length: int = 1
    seed: int = 42
    device: str = "cuda"
    amp: bool = True
    batch_size: int = 64
    grad_accum_steps: int = 1
    num_workers: int = 4
    pin_memory: bool = False
    persistent_workers: bool = True
    epochs: int = 100
    early_stopping_patience: int = 15
    early_stopping_min_delta: float = 0.0
    optimizer: str = "adamw"
    lr: float = 3e-4
    backbone_lr: float | None = None
    weight_decay: float = 1e-4
    loss: str = "smooth_l1"
    smooth_l1_beta: float = 0.10
    axis_weights: tuple[float, float, float, float] = (1.0, 1.0, 1.0, 1.0)
    active_weight: float = 1.0
    neutral_weight: float = 1.0
    active_threshold: float = 0.05
    save_diagnostic_checkpoints: bool = True
    scheduler: str = "reduce_lr_on_plateau"
    lr_factor: float = 0.5
    lr_patience: int = 5
    min_lr: float = 1e-6
    grad_clip_norm: float | None = None
    selection_metric: str = "val_loss"
    augmentations: tuple[str, ...] = ()
    overfit_subset_size: int | None = None
    model: BCModelConfig = field(default_factory=CompactCNNConfig)

    @property
    def effective_batch_size(self) -> int:
        return int(self.batch_size) * int(self.grad_accum_steps)

    @property
    def is_weighted_loss(self) -> bool:
        return (
            any(abs(float(w) - 1.0) > 1e-12 for w in self.axis_weights)
            or abs(float(self.active_weight) - 1.0) > 1e-12
            or abs(float(self.neutral_weight) - 1.0) > 1e-12
        )

    def __post_init__(self) -> None:
        if self.experiment_id not in EXPERIMENT_IDS:
            raise ValueError(f"experiment_id={self.experiment_id!r} not in {EXPERIMENT_IDS}.")
        if not self.experiment_name.strip():
            raise ValueError("experiment_name must be non-empty.")
        if type(self.sequence_length) is not int or self.sequence_length not in SUPPORTED_SEQ_LENGTHS:
            raise ValueError(
                f"sequence_length={self.sequence_length!r} not in supported {SUPPORTED_SEQ_LENGTHS}."
            )
        model_seq_len = get_model_sequence_length(self.model)
        if self.sequence_length != model_seq_len:
            raise ValueError(
                f"sequence_length mismatch: training config has T={self.sequence_length}, "
                f"but model '{self.model.architecture}' expects T={model_seq_len}."
            )
        if getattr(self.model, "pretrained", False) and self.normalization_policy not in IMAGENET_NORMALIZATION_POLICIES:
            raise ValueError(
                f"Pretrained model '{self.model.architecture}' requires official ImageNet normalization "
                f"({sorted(IMAGENET_NORMALIZATION_POLICIES)}), got normalization_policy={self.normalization_policy!r}."
            )
        if self.seed < 0:
            raise ValueError(f"seed must be >= 0, got {self.seed}")
        if self.device not in ("cuda", "cpu", "auto"):
            raise ValueError(f"device must be 'cuda', 'cpu', or 'auto', got {self.device!r}")
        if self.batch_size <= 0 or self.num_workers < 0 or self.epochs <= 0:
            raise ValueError("batch_size and epochs must be > 0; num_workers must be >= 0.")
        if type(self.grad_accum_steps) is not int or self.grad_accum_steps <= 0:
            raise ValueError(f"grad_accum_steps must be a positive int, got {self.grad_accum_steps!r}")
        if self.early_stopping_patience < 0:
            raise ValueError("early_stopping_patience must be >= 0.")
        if self.optimizer != "adamw":
            raise ValueError(f"Unsupported optimizer: {self.optimizer!r}")
        if self.lr <= 0 or self.weight_decay < 0:
            raise ValueError("lr must be > 0 and weight_decay >= 0.")
        if self.backbone_lr is not None and self.backbone_lr <= 0:
            raise ValueError(f"backbone_lr must be > 0 when set, got {self.backbone_lr!r}")
        if getattr(self.model, "action_representation", ActionRepresentation.PHYSICAL) != ActionRepresentation.PHYSICAL:
            if self.is_weighted_loss or self.loss != "smooth_l1" or self.smooth_l1_beta != 0.1:
                raise ValueError("V5 requires unweighted SmoothL1 with beta=0.1.")
        if self.loss not in ("smooth_l1", "weighted_smooth_l1"):
            raise ValueError(f"Unsupported loss: {self.loss!r}")
        if isinstance(self.smooth_l1_beta, bool) or not math.isfinite(float(self.smooth_l1_beta)) or float(self.smooth_l1_beta) <= 0:
            raise ValueError(f"smooth_l1_beta must be finite and > 0, got {self.smooth_l1_beta!r}")
        if len(self.axis_weights) != 4 or any(
            isinstance(w, bool) or not math.isfinite(float(w)) or float(w) <= 0 for w in self.axis_weights
        ):
            raise ValueError(f"axis_weights must have 4 finite positive floats, got {self.axis_weights!r}")
        if isinstance(self.active_weight, bool) or not math.isfinite(float(self.active_weight)) or float(self.active_weight) <= 0:
            raise ValueError(f"active_weight must be finite and > 0, got {self.active_weight!r}")
        if isinstance(self.neutral_weight, bool) or not math.isfinite(float(self.neutral_weight)) or float(self.neutral_weight) <= 0:
            raise ValueError(f"neutral_weight must be finite and > 0, got {self.neutral_weight!r}")
        if isinstance(self.active_threshold, bool) or not math.isfinite(float(self.active_threshold)) or float(self.active_threshold) < 0:
            raise ValueError(f"active_threshold must be finite and >= 0, got {self.active_threshold!r}")
        if self.scheduler not in ("reduce_lr_on_plateau", "none"):
            raise ValueError(f"Unsupported scheduler: {self.scheduler!r}")
        if not (0.0 < self.lr_factor < 1.0):
            raise ValueError("lr_factor must be in (0, 1).")
        if self.lr_patience < 0:
            raise ValueError("lr_patience must be >= 0.")
        if self.selection_metric != "val_loss":
            raise ValueError(f"Checkpoint selection_metric must be 'val_loss', got {self.selection_metric!r}")
        if self.augmentations:
            raise ValueError("Augmentations are disabled in this stage (must be empty).")
        if self.overfit_subset_size is not None and self.overfit_subset_size <= 0:
            raise ValueError("overfit_subset_size must be positive when set.")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["exclude_train_sessions"] = list(self.exclude_train_sessions)
        d["axis_weights"] = {ax: float(w) for ax, w in zip(TARGET_ORDER, self.axis_weights)}
        d["is_weighted_loss"] = self.is_weighted_loss
        d["augmentations"] = list(self.augmentations)
        d["effective_batch_size"] = self.effective_batch_size
        d["model"] = self.model.to_dict()
        return d

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "BCTrainingConfig":
        aw_raw = raw.get("axis_weights", (1.0, 1.0, 1.0, 1.0))
        if isinstance(aw_raw, dict):
            axis_weights = tuple(float(aw_raw[ax]) for ax in TARGET_ORDER)
        else:
            axis_weights = tuple(float(w) for w in aw_raw)
        model_raw = raw.get("model") or {}
        model_cfg = parse_model_config(model_raw)
        seq_len_raw = raw.get("sequence_length")
        seq_len = get_model_sequence_length(model_cfg) if seq_len_raw is None else int(seq_len_raw)
        grad_clip = raw.get("grad_clip_norm")
        overfit_n = raw.get("overfit_subset_size")
        backbone_lr_raw = raw.get("backbone_lr")
        return cls(
            config_version=str(raw.get("config_version", "1.0")),
            experiment_id=str(raw.get("experiment_id", "BC-01")),
            experiment_name=str(raw.get("experiment_name", "bc01_compact_cnn_v1")),
            regime=str(raw.get("regime", "full_train")),
            description=str(raw.get("description", "")),
            snapshot_dir=str(raw.get("snapshot_dir", DEFAULT_SNAPSHOT_REL)),
            sessions_root=str(raw.get("sessions_root", "data/sessions")),
            models_root=str(raw.get("models_root", "models/behavioral_cloning")),
            experiments_root=str(raw.get("experiments_root", "experiments/behavioral_cloning")),
            exclude_train_sessions=tuple(str(s) for s in raw.get("exclude_train_sessions", ())),
            normalization_policy=str(raw.get("normalization_policy", "official_snapshot_full_train")),
            sequence_length=seq_len,
            seed=int(raw.get("seed", 42)),
            device=str(raw.get("device", "cuda")),
            amp=bool(raw.get("amp", True)),
            batch_size=int(raw.get("batch_size", 64)),
            grad_accum_steps=int(raw.get("grad_accum_steps", 1)),
            num_workers=int(raw.get("num_workers", 4)),
            pin_memory=bool(raw.get("pin_memory", False)),
            persistent_workers=bool(raw.get("persistent_workers", True)),
            epochs=int(raw.get("epochs", 100)),
            early_stopping_patience=int(raw.get("early_stopping_patience", 15)),
            early_stopping_min_delta=float(raw.get("early_stopping_min_delta", 0.0)),
            optimizer=str(raw.get("optimizer", "adamw")),
            lr=float(raw.get("lr", 3e-4)),
            backbone_lr=None if backbone_lr_raw is None else float(backbone_lr_raw),
            weight_decay=float(raw.get("weight_decay", 1e-4)),
            loss=str(raw.get("loss", "smooth_l1")),
            smooth_l1_beta=float(raw.get("smooth_l1_beta", 0.10)),
            axis_weights=axis_weights,  # type: ignore[arg-type]
            active_weight=float(raw.get("active_weight", 1.0)),
            neutral_weight=float(raw.get("neutral_weight", 1.0)),
            active_threshold=float(raw.get("active_threshold", 0.05)),
            save_diagnostic_checkpoints=bool(raw.get("save_diagnostic_checkpoints", True)),
            scheduler=str(raw.get("scheduler", "reduce_lr_on_plateau")),
            lr_factor=float(raw.get("lr_factor", 0.5)),
            lr_patience=int(raw.get("lr_patience", 5)),
            min_lr=float(raw.get("min_lr", 1e-6)),
            grad_clip_norm=None if grad_clip is None else float(grad_clip),
            selection_metric=str(raw.get("selection_metric", "val_loss")),
            augmentations=tuple(str(a) for a in raw.get("augmentations", ())),
            overfit_subset_size=None if overfit_n is None else int(overfit_n),
            model=model_cfg,
        )


def load_training_config(path: Path) -> BCTrainingConfig:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid BC training config JSON: {path}")
    return BCTrainingConfig.from_dict(raw)


__all__ = [
    "BCTrainingConfig",
    "DEFAULT_SNAPSHOT_REL",
    "load_training_config",
]
