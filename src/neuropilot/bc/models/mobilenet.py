"""BC-03 MobileNetV3-Small architecture with configurable Transfer Learning (E05-I5/I6).

Uses official `torchvision.models.mobilenet_v3_small` with ImageNet-1K pretrained weights
(`IMAGENET1K_V1`). Accepts full 16:9 RGB frames `[B, 3, 126, 224]` without cropping or
aspect-ratio distortion, producing 4 bounded flight commands `[throttle, yaw, pitch, roll]`.

Supports the same three Transfer Learning policies as BC-02 ResNet18, adapted to MobileNetV3-Small's
13 sequential feature blocks (`features[0..12]`):
- `frozen_backbone`: all `features[0..12]` frozen; only regression head trained.
- `partial_finetune`: `features[0..trainable_from_block-1]` frozen; `features[trainable_from_block..12]`
  (default `trainable_from_block=9`, last 3 inverted residual blocks + final 1x1 conv) + head trained.
- `full_finetune`: all `features[0..12]` + regression head trained.

Never silently falls back to random initialization when `pretrained=True`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
import torchvision.models as tv_models

from neuropilot.bc.config import TARGET_ORDER, TARGET_RANGES
from neuropilot.bc.models.cnn import apply_command_activations
from neuropilot.bc.models.resnet import (
    FREEZE_POLICIES,
    IMAGENET_NORM_MEAN,
    IMAGENET_NORM_STD,
    _sha256_if_exists,
)

MOBILENET_V3_SMALL_NUM_BLOCKS = 13  # features[0..12]
DEFAULT_MOBILENET_TRAINABLE_FROM_BLOCK = 9  # features[9..12] trainable in partial_finetune


def _resolve_mobilenet_v3_small_weights(weights_id: str) -> tv_models.MobileNet_V3_Small_Weights:
    try:
        return tv_models.MobileNet_V3_Small_Weights[weights_id]
    except KeyError as exc:
        valid = [w.name for w in tv_models.MobileNet_V3_Small_Weights]
        raise ValueError(
            f"Unsupported MobileNetV3-Small weights_id={weights_id!r}; expected one of {valid}."
        ) from exc


@dataclass(frozen=True)
class MobileNetV3SmallBCConfig:
    """Serializable configuration for BC-03 MobileNetV3-Small Behavioral Cloning policy."""

    architecture: str = "MobileNetV3SmallBC"
    model_version: str = "1.0"
    in_channels: int = 3
    input_height: int = 126
    input_width: int = 224
    sequence_length: int = 1
    pretrained: bool = True
    weights_id: str = "IMAGENET1K_V1"
    freeze_policy: str = "partial_finetune"
    trainable_from_block: int = DEFAULT_MOBILENET_TRAINABLE_FROM_BLOCK
    head_hidden: int = 256
    dropout: float = 0.1
    num_outputs: int = 4

    def __post_init__(self) -> None:
        if self.architecture != "MobileNetV3SmallBC":
            raise ValueError(f"Unsupported architecture: {self.architecture!r}")
        if self.in_channels != 3:
            raise ValueError(f"MobileNetV3SmallBC requires 3 RGB channels, got {self.in_channels}.")
        if self.input_height <= 0 or self.input_width <= 0:
            raise ValueError(f"Invalid spatial dimensions: ({self.input_height}, {self.input_width})")
        if self.sequence_length != 1:
            raise ValueError(f"MobileNetV3SmallBC expects sequence_length=1, got {self.sequence_length}.")
        if self.freeze_policy not in FREEZE_POLICIES:
            raise ValueError(f"freeze_policy must be in {FREEZE_POLICIES}, got {self.freeze_policy!r}")
        if not (0 <= int(self.trainable_from_block) <= MOBILENET_V3_SMALL_NUM_BLOCKS):
            raise ValueError(
                f"trainable_from_block must be in [0, {MOBILENET_V3_SMALL_NUM_BLOCKS}], "
                f"got {self.trainable_from_block!r}"
            )
        if self.pretrained:
            _resolve_mobilenet_v3_small_weights(self.weights_id)
        if self.head_hidden <= 0:
            raise ValueError("head_hidden must be positive.")
        if not (0.0 <= float(self.dropout) < 1.0):
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout!r}")
        if self.num_outputs != 4:
            raise ValueError(f"BC-03 requires exactly 4 outputs {TARGET_ORDER}, got {self.num_outputs}")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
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
    def from_dict(cls, data: dict[str, Any]) -> "MobileNetV3SmallBCConfig":
        return cls(
            architecture=str(data.get("architecture", "MobileNetV3SmallBC")),
            model_version=str(data.get("model_version", "1.0")),
            in_channels=int(data.get("in_channels", 3)),
            input_height=int(data.get("input_height", 126)),
            input_width=int(data.get("input_width", 224)),
            sequence_length=int(data.get("sequence_length", 1)),
            pretrained=bool(data.get("pretrained", True)),
            weights_id=str(data.get("weights_id", "IMAGENET1K_V1")),
            freeze_policy=str(data.get("freeze_policy", "partial_finetune")),
            trainable_from_block=int(
                data.get("trainable_from_block", DEFAULT_MOBILENET_TRAINABLE_FROM_BLOCK)
            ),
            head_hidden=int(data.get("head_hidden", 256)),
            dropout=float(data.get("dropout", 0.1)),
            num_outputs=int(data.get("num_outputs", 4)),
        )


class MobileNetV3SmallBC(nn.Module):
    """Torchvision MobileNetV3-Small visual backbone + 4-axis bounded regression head."""

    def __init__(
        self,
        config: MobileNetV3SmallBCConfig | None = None,
        *,
        load_pretrained: bool = True,
    ) -> None:
        super().__init__()
        self.config = config or MobileNetV3SmallBCConfig()
        self._weights_enum: tv_models.MobileNet_V3_Small_Weights | None = None
        self._weights_loaded_from_pretrained = False

        weights_arg = None
        if self.config.pretrained:
            self._weights_enum = _resolve_mobilenet_v3_small_weights(self.config.weights_id)
            if load_pretrained:
                weights_arg = self._weights_enum

        try:
            base = tv_models.mobilenet_v3_small(weights=weights_arg)
        except Exception as exc:
            if self.config.pretrained and load_pretrained:
                raise RuntimeError(
                    f"Failed to load official pretrained MobileNetV3-Small weights '{self.config.weights_id}'. "
                    "Refusing to silently fall back to random initialization."
                ) from exc
            raise

        self._weights_loaded_from_pretrained = bool(self.config.pretrained and load_pretrained)

        self.features = base.features
        self.avgpool = base.avgpool
        # Final conv block features[12] outputs 576 channels on MobileNetV3-Small.
        self.feature_dim = int(base.classifier[0].in_features)  # 576

        self.head = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Dropout(p=self.config.dropout),
            nn.Linear(self.feature_dim, self.config.head_hidden),
            nn.Hardswish(inplace=True),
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
            for p in self.features.parameters():
                p.requires_grad = True
        elif policy == "frozen_backbone":
            for p in self.features.parameters():
                p.requires_grad = False
        elif policy == "partial_finetune":
            for idx, block in enumerate(self.features):
                req = idx >= self.config.trainable_from_block
                for p in block.parameters():
                    p.requires_grad = req
        else:
            raise ValueError(f"Unknown freeze_policy: {policy!r}")

        for p in self.head.parameters():
            p.requires_grad = True

    def train(self, mode: bool = True) -> "MobileNetV3SmallBC":
        """Keep completely frozen BatchNorm2d layers in eval mode so pretrained statistics do not drift."""
        super().train(mode)
        if mode:
            for module in self.features.modules():
                if isinstance(module, nn.BatchNorm2d):
                    params = list(module.parameters())
                    if params and all(not p.requires_grad for p in params):
                        module.eval()
        return self

    def get_parameter_groups(self, backbone_lr: float, head_lr: float) -> list[dict[str, Any]]:
        backbone_params = [p for p in self.features.parameters() if p.requires_grad]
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
        for idx, block in enumerate(self.features):
            params = list(block.parameters())
            if params and all(p.requires_grad for p in params):
                trainable_layers.append(f"features.{idx}")
            elif params and all(not p.requires_grad for p in params):
                frozen_layers.append(f"features.{idx}")
            elif params:
                trainable_layers.append(f"features.{idx} (partial)")
        trainable_layers.append("head")
        return {
            "trainable_layers": trainable_layers,
            "frozen_layers": frozen_layers,
        }

    def get_pretrained_metadata(self) -> dict[str, Any]:
        url = self._weights_enum.url if self._weights_enum is not None else None
        cache_path = (Path(torch.hub.get_dir()) / "checkpoints" / Path(url).name) if url else None
        sha256 = _sha256_if_exists(cache_path) if cache_path is not None else None
        cache_bytes = cache_path.stat().st_size if (cache_path is not None and cache_path.is_file()) else None
        freeze_summary = self.get_layer_freeze_summary()
        return {
            "pretrained": bool(self.config.pretrained),
            "weights_id": self.config.weights_id if self.config.pretrained else None,
            "source": (
                f"torchvision.models.MobileNet_V3_Small_Weights.{self.config.weights_id}"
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
            "trainable_from_block": self.config.trainable_from_block,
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
        feats = self.avgpool(self.features(x))
        return self.head(feats)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return apply_command_activations(self.forward_raw(x))

    def count_parameters(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        backbone_total = sum(p.numel() for p in self.features.parameters())
        backbone_trainable = sum(p.numel() for p in self.features.parameters() if p.requires_grad)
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
                    "stage": "mobilenet_v3_small_features_avgpool",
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
    "DEFAULT_MOBILENET_TRAINABLE_FROM_BLOCK",
    "MOBILENET_V3_SMALL_NUM_BLOCKS",
    "MobileNetV3SmallBC",
    "MobileNetV3SmallBCConfig",
]
