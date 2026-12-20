"""BC-02 ResNet18 architecture with configurable Transfer Learning for Behavioral Cloning (E05-I5/I6).

Uses official `torchvision.models.resnet18` with ImageNet-1K pretrained weights (`IMAGENET1K_V1`).
Accepts full 16:9 RGB frames `[B, 3, 126, 224]` without cropping or aspect-ratio distortion,
producing 4 bounded flight commands `[throttle, yaw, pitch, roll]`.

Supports three explicit Transfer Learning regimes:
- `frozen_backbone`: all ResNet18 conv/BN stages frozen; only regression head trained.
- `partial_finetune`: stem (`conv1`, `bn1`) and early stages (`layer1`, `layer2`) frozen;
  high-level stages (`layer3`, `layer4` by default) + regression head trained.
- `full_finetune`: all ResNet18 stages + regression head trained.

Never silently falls back to random initialization when `pretrained=True`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
from pathlib import Path
from typing import Any

import torch
from torch import nn
import torchvision.models as tv_models

from neuropilot.bc.config import TARGET_ORDER, TARGET_RANGES
from neuropilot.bc.models.cnn import apply_command_activations

FREEZE_POLICIES: tuple[str, ...] = ("frozen_backbone", "partial_finetune", "full_finetune")
RESNET18_STAGES: tuple[str, ...] = ("conv1", "bn1", "layer1", "layer2", "layer3", "layer4")
DEFAULT_RESNET18_TRAINABLE_STAGES: tuple[str, ...] = ("layer3", "layer4")
IMAGENET_NORM_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_NORM_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)


def _sha256_if_exists(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _resolve_resnet18_weights(weights_id: str) -> tv_models.ResNet18_Weights:
    try:
        return tv_models.ResNet18_Weights[weights_id]
    except KeyError as exc:
        valid = [w.name for w in tv_models.ResNet18_Weights]
        raise ValueError(f"Unsupported ResNet18 weights_id={weights_id!r}; expected one of {valid}.") from exc


@dataclass(frozen=True)
class ResNet18BCConfig:
    """Serializable configuration for BC-02 ResNet18 Behavioral Cloning policy."""

    architecture: str = "ResNet18BC"
    model_version: str = "1.0"
    in_channels: int = 3
    input_height: int = 126
    input_width: int = 224
    sequence_length: int = 1
    pretrained: bool = True
    weights_id: str = "IMAGENET1K_V1"
    freeze_policy: str = "partial_finetune"
    trainable_stages: tuple[str, ...] = DEFAULT_RESNET18_TRAINABLE_STAGES
    head_hidden: int = 256
    dropout: float = 0.1
    num_outputs: int = 4

    def __post_init__(self) -> None:
        if self.architecture != "ResNet18BC":
            raise ValueError(f"Unsupported architecture: {self.architecture!r}")
        if self.in_channels != 3:
            raise ValueError(f"ResNet18BC requires 3 RGB channels, got {self.in_channels}.")
        if self.input_height <= 0 or self.input_width <= 0:
            raise ValueError(f"Invalid spatial dimensions: ({self.input_height}, {self.input_width})")
        if self.sequence_length != 1:
            raise ValueError(f"ResNet18BC expects sequence_length=1, got {self.sequence_length}.")
        if self.freeze_policy not in FREEZE_POLICIES:
            raise ValueError(f"freeze_policy must be in {FREEZE_POLICIES}, got {self.freeze_policy!r}")
        for st in self.trainable_stages:
            if st not in RESNET18_STAGES:
                raise ValueError(f"Unknown ResNet18 stage {st!r}; expected subset of {RESNET18_STAGES}.")
        if self.pretrained:
            _resolve_resnet18_weights(self.weights_id)
        if self.head_hidden <= 0:
            raise ValueError("head_hidden must be positive.")
        if not (0.0 <= float(self.dropout) < 1.0):
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout!r}")
        if self.num_outputs != 4:
            raise ValueError(f"BC-02 requires exactly 4 outputs {TARGET_ORDER}, got {self.num_outputs}")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["trainable_stages"] = list(self.trainable_stages)
        d["target_order"] = list(TARGET_ORDER)
        d["target_ranges"] = {k: list(v) for k, v in TARGET_RANGES.items()}
        d["output_activations"] = {
            "throttle": "sigmoid",
            "yaw": "tanh",
            "pitch": "tanh",
            "roll": "tanh",
        }
        d["normalization_expected"] = {
            "policy": "imagenet_official",
            "mean": list(IMAGENET_NORM_MEAN),
            "std": list(IMAGENET_NORM_STD),
        }
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ResNet18BCConfig":
        return cls(
            architecture=str(data.get("architecture", "ResNet18BC")),
            model_version=str(data.get("model_version", "1.0")),
            in_channels=int(data.get("in_channels", 3)),
            input_height=int(data.get("input_height", 126)),
            input_width=int(data.get("input_width", 224)),
            sequence_length=int(data.get("sequence_length", 1)),
            pretrained=bool(data.get("pretrained", True)),
            weights_id=str(data.get("weights_id", "IMAGENET1K_V1")),
            freeze_policy=str(data.get("freeze_policy", "partial_finetune")),
            trainable_stages=tuple(str(s) for s in data.get("trainable_stages", DEFAULT_RESNET18_TRAINABLE_STAGES)),
            head_hidden=int(data.get("head_hidden", 256)),
            dropout=float(data.get("dropout", 0.1)),
            num_outputs=int(data.get("num_outputs", 4)),
        )


class ResNet18BC(nn.Module):
    """Torchvision ResNet18 visual backbone + 4-axis bounded regression head."""

    def __init__(
        self,
        config: ResNet18BCConfig | None = None,
        *,
        load_pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.config = config or ResNet18BCConfig()
        self._weights_enum: tv_models.ResNet18_Weights | None = None
        self._weights_loaded_from_pretrained = False

        weights_arg = None
        if self.config.pretrained:
            self._weights_enum = _resolve_resnet18_weights(self.config.weights_id)
            if load_pretrained:
                weights_arg = self._weights_enum

        try:
            base = tv_models.resnet18(weights=weights_arg)
        except Exception as exc:
            if self.config.pretrained and load_pretrained:
                raise RuntimeError(
                    f"Failed to load official pretrained ResNet18 weights '{self.config.weights_id}'. "
                    "Refusing to silently fall back to random initialization."
                ) from exc
            raise

        self._weights_loaded_from_pretrained = bool(self.config.pretrained and load_pretrained)

        # Retain convolutional backbone and adaptive average pool; discard unused 1000-class fc.
        self.feature_dim = int(base.fc.in_features)  # 512
        base.fc = nn.Identity()
        self.backbone = base

        self.head = nn.Sequential(
            nn.Dropout(p=self.config.dropout),
            nn.Linear(self.feature_dim, self.config.head_hidden),
            nn.SiLU(inplace=True),
            nn.Dropout(p=self.config.dropout),
            nn.Linear(self.config.head_hidden, self.config.num_outputs),
        )
        self._init_head_weights()
        self._apply_freeze_policy()

    def _init_head_weights(self) -> None:
        for module in self.head.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, mode="fan_in", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        final_linear = self.head[-1]
        assert isinstance(final_linear, nn.Linear)
        nn.init.xavier_uniform_(final_linear.weight, gain=0.1)
        nn.init.zeros_(final_linear.bias)

    def _apply_freeze_policy(self) -> None:
        policy = self.config.freeze_policy
        if policy == "full_finetune":
            for p in self.backbone.parameters():
                p.requires_grad = True
        elif policy == "frozen_backbone":
            for p in self.backbone.parameters():
                p.requires_grad = False
        elif policy == "partial_finetune":
            for p in self.backbone.parameters():
                p.requires_grad = False
            for stage_name in self.config.trainable_stages:
                stage_mod = getattr(self.backbone, stage_name)
                for p in stage_mod.parameters():
                    p.requires_grad = True
        else:
            raise ValueError(f"Unknown freeze_policy: {policy!r}")

        for p in self.head.parameters():
            p.requires_grad = True

    def train(self, mode: bool = True) -> "ResNet18BC":
        """Keep completely frozen BatchNorm2d layers in eval mode so pretrained statistics do not drift."""
        super().train(mode)
        if mode:
            for module in self.backbone.modules():
                if isinstance(module, nn.BatchNorm2d):
                    params = list(module.parameters())
                    if params and all(not p.requires_grad for p in params):
                        module.eval()
        return self

    def get_parameter_groups(self, backbone_lr: float, head_lr: float) -> list[dict[str, Any]]:
        """Return optimizer parameter groups supporting differential backbone vs head learning rates."""
        backbone_params = [p for p in self.backbone.parameters() if p.requires_grad]
        head_params = [p for p in self.head.parameters() if p.requires_grad]
        groups: list[dict[str, Any]] = []
        if backbone_params:
            groups.append({"name": "backbone", "params": backbone_params, "lr": float(backbone_lr)})
        if head_params:
            groups.append({"name": "head", "params": head_params, "lr": float(head_lr)})
        return groups

    def get_layer_freeze_summary(self) -> dict[str, list[str]]:
        trainable_layers: list[str] = []
        frozen_layers: list[str] = []
        for stage in RESNET18_STAGES:
            mod = getattr(self.backbone, stage)
            params = list(mod.parameters())
            if params and all(p.requires_grad for p in params):
                trainable_layers.append(f"backbone.{stage}")
            elif params and all(not p.requires_grad for p in params):
                frozen_layers.append(f"backbone.{stage}")
            elif params:
                trainable_layers.append(f"backbone.{stage} (partial)")
        trainable_layers.append("head")
        return {
            "trainable_layers": trainable_layers,
            "frozen_layers": frozen_layers,
        }

    def get_pretrained_metadata(self) -> dict[str, Any]:
        """Return full provenance metadata for pretrained weights, file hash, normalization, and freeze policy."""
        url = self._weights_enum.url if self._weights_enum is not None else None
        cache_path = (Path(torch.hub.get_dir()) / "checkpoints" / Path(url).name) if url else None
        sha256 = _sha256_if_exists(cache_path) if cache_path is not None else None
        cache_bytes = cache_path.stat().st_size if (cache_path is not None and cache_path.is_file()) else None
        freeze_summary = self.get_layer_freeze_summary()
        return {
            "pretrained": bool(self.config.pretrained),
            "weights_id": self.config.weights_id if self.config.pretrained else None,
            "source": (
                f"torchvision.models.ResNet18_Weights.{self.config.weights_id}"
                if self.config.pretrained
                else None
            ),
            "weights_url": url,
            "weights_cache_path": str(cache_path) if cache_path is not None else None,
            "weights_file_sha256": sha256,
            "weights_file_bytes": cache_bytes,
            "normalization": {
                "policy": "imagenet_official",
                "mean": list(IMAGENET_NORM_MEAN),
                "std": list(IMAGENET_NORM_STD),
                "scale": "0_to_1_rgb",
            },
            "freeze_policy": self.config.freeze_policy,
            "frozen_bn_eval_locked": True,
            **freeze_summary,
            "parameters": self.count_parameters(),
        }

    def forward_raw(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"Expected 4D input tensor (B, C, H, W), got shape {tuple(x.shape)}.")
        if x.shape[1] != self.config.in_channels:
            raise ValueError(f"Expected {self.config.in_channels} input channels, got {x.shape[1]}.")
        if x.shape[2] != self.config.input_height or x.shape[3] != self.config.input_width:
            raise ValueError(
                f"Expected spatial size ({self.config.input_height}, {self.config.input_width}), "
                f"got ({x.shape[2]}, {x.shape[3]})."
            )
        feats = self.backbone(x)
        return self.head(feats)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return apply_command_activations(self.forward_raw(x))

    def count_parameters(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        backbone_total = sum(p.numel() for p in self.backbone.parameters())
        backbone_trainable = sum(p.numel() for p in self.backbone.parameters() if p.requires_grad)
        head_total = sum(p.numel() for p in self.head.parameters())
        return {
            "total": int(total),
            "trainable": int(trainable),
            "frozen": int(total - trainable),
            "backbone_total": int(backbone_total),
            "backbone_trainable": int(backbone_trainable),
            "head": int(head_total),
        }

    def trace_architecture(self, batch_size: int = 1) -> dict[str, Any]:
        from neuropilot.bc.models.registry import estimate_model_macs_flops

        input_shape = (batch_size, self.config.in_channels, self.config.input_height, self.config.input_width)
        profile = estimate_model_macs_flops(
            self,
            (1, self.config.in_channels, self.config.input_height, self.config.input_width),
        )
        param_counts = self.count_parameters()
        return {
            "architecture": self.config.architecture,
            "model_version": self.config.model_version,
            "sequence_length": 1,
            "input_shape": list(input_shape),
            "config": self.config.to_dict(),
            "pretrained_metadata": self.get_pretrained_metadata(),
            "parameters": param_counts,
            "macs_per_sample": int(profile["macs"]),
            "flops_per_sample": int(profile["flops"]),
            "mmacs_per_sample": round(profile["macs"] / 1e6, 3),
            "mflops_per_sample": round(profile["flops"] / 1e6, 3),
            "fp32_weights_mib": round((param_counts["total"] * 4) / (1024**2), 3),
            "stages": [
                {"stage": "input", "output_shape": list(input_shape)},
                {
                    "stage": "resnet18_backbone_avgpool",
                    "output_shape": [batch_size, self.feature_dim],
                    "params": param_counts["backbone_total"],
                    "trainable_params": param_counts["backbone_trainable"],
                },
                {
                    "stage": "regression_head",
                    "output_shape": [batch_size, self.config.num_outputs],
                    "params": param_counts["head"],
                },
            ],
        }


__all__ = [
    "DEFAULT_RESNET18_TRAINABLE_STAGES",
    "FREEZE_POLICIES",
    "IMAGENET_NORM_MEAN",
    "IMAGENET_NORM_STD",
    "RESNET18_STAGES",
    "ResNet18BC",
    "ResNet18BCConfig",
]
