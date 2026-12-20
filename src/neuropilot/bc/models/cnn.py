"""BC-01 CompactCNN architecture for single-frame Behavioral Cloning (E05-I4).

Maps normalized RGB frames `(B, 3, 126, 224)` (16:9) directly to the 4 continuous
flight commands in strict contractual order `[throttle, yaw, pitch, roll]`:
- throttle: sigmoid -> (0, 1)
- yaw, pitch, roll: tanh -> (-1, 1)

Preserves spatial geometry before the fully connected head via a 1x1 convolutional
projection + Flatten (no GlobalAveragePooling). Trained from scratch with zero
pretrained weights.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import nn

from neuropilot.bc.action_representation import ActionRepresentation
from neuropilot.bc.config import TARGET_ORDER, TARGET_RANGES

DEFAULT_CONV_CHANNELS: tuple[int, ...] = (32, 64, 96, 128, 192)


@dataclass(frozen=True)
class CompactCNNConfig:
    """Serializable architecture configuration for BC-01 CompactCNN."""

    architecture: str = "CompactCNN"
    in_channels: int = 3
    input_height: int = 126
    input_width: int = 224
    conv_channels: tuple[int, ...] = DEFAULT_CONV_CHANNELS
    proj_channels: int = 64
    fc_hidden: int = 256
    dropout: float = 0.1
    num_outputs: int = 4

    action_representation: ActionRepresentation = ActionRepresentation.PHYSICAL

    def __post_init__(self) -> None:
        if self.architecture != "CompactCNN":
            raise ValueError(f"Unsupported architecture: {self.architecture!r}")
        if self.in_channels <= 0 or self.input_height <= 0 or self.input_width <= 0:
            raise ValueError(
                f"Invalid input shape: ({self.in_channels}, {self.input_height}, {self.input_width})"
            )
        if len(self.conv_channels) != 5 or any(int(c) <= 0 for c in self.conv_channels):
            raise ValueError(f"CompactCNN requires exactly 5 positive conv channels, got {self.conv_channels!r}")
        if self.proj_channels <= 0 or self.fc_hidden <= 0:
            raise ValueError("proj_channels and fc_hidden must be positive.")
        if not (0.0 <= float(self.dropout) < 1.0):
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout!r}")
        if self.num_outputs != 4:
            raise ValueError(f"BC-01 requires exactly 4 outputs {TARGET_ORDER}, got {self.num_outputs}")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["action_representation"] = self.action_representation.value
        d["conv_channels"] = list(self.conv_channels)
        d["target_order"] = list(TARGET_ORDER)
        d["target_ranges"] = {k: list(v) for k, v in TARGET_RANGES.items()}
        internal_activations = {
            "throttle": self.action_representation.metadata()["throttle_activation"],
            "yaw": "tanh",
            "pitch": "tanh",
            "roll": "tanh",
        }
        # Kept for backward compatibility with legacy checkpoints; reflects internal head activation.
        d["output_activations"] = dict(internal_activations)
        # Explicit public inference contract: `model(x)` ALWAYS returns physical commands.
        d["internal_output_activations"] = dict(internal_activations)
        d["public_output_space"] = "physical"
        d["forward_returns_physical"] = True
        d["apply_external_throttle_decode"] = False
        d["pretrained"] = False
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CompactCNNConfig":
        return cls(
            action_representation=ActionRepresentation(data.get("action_representation", ActionRepresentation.PHYSICAL)),
            architecture=str(data.get("architecture", "CompactCNN")),
            in_channels=int(data.get("in_channels", 3)),
            input_height=int(data.get("input_height", 126)),
            input_width=int(data.get("input_width", 224)),
            conv_channels=tuple(int(c) for c in data.get("conv_channels", DEFAULT_CONV_CHANNELS)),
            proj_channels=int(data.get("proj_channels", 64)),
            fc_hidden=int(data.get("fc_hidden", 256)),
            dropout=float(data.get("dropout", 0.1)),
            num_outputs=int(data.get("num_outputs", 4)),
        )


def _conv_block(in_ch: int, out_ch: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=2, padding=1, bias=False),
        nn.BatchNorm2d(out_ch),
        nn.SiLU(inplace=True),
    )


def _spatial_after_stride2_blocks(height: int, width: int, num_blocks: int) -> tuple[int, int]:
    h, w = int(height), int(width)
    for _ in range(num_blocks):
        h = (h + 2 * 1 - 3) // 2 + 1
        w = (w + 2 * 1 - 3) // 2 + 1
    return h, w


class CompactCNN(nn.Module):
    """5-block convolutional policy network with spatial 1x1 projection and bounded command heads."""

    def __init__(self, config: CompactCNNConfig | None = None) -> None:
        super().__init__()
        self.config = config or CompactCNNConfig()

        blocks: list[nn.Module] = []
        c_in = self.config.in_channels
        for c_out in self.config.conv_channels:
            blocks.append(_conv_block(c_in, c_out))
            c_in = c_out
        self.backbone = nn.Sequential(*blocks)

        self.spatial_proj = nn.Sequential(
            nn.Conv2d(c_in, self.config.proj_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(self.config.proj_channels),
            nn.SiLU(inplace=True),
        )

        feat_h, feat_w = _spatial_after_stride2_blocks(
            self.config.input_height,
            self.config.input_width,
            len(self.config.conv_channels),
        )
        self.feature_spatial_shape = (feat_h, feat_w)
        self.flatten_dim = self.config.proj_channels * feat_h * feat_w

        self.head = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Dropout(p=self.config.dropout),
            nn.Linear(self.flatten_dim, self.config.fc_hidden),
            nn.SiLU(inplace=True),
            nn.Dropout(p=self.config.dropout),
            nn.Linear(self.config.fc_hidden, self.config.num_outputs),
        )

        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, mode="fan_in", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        # Initialize final linear layer with small weights and zero bias so initial predictions
        # start near the neutral reference [0.5, 0.0, 0.0, 0.0] without early saturation.
        final_linear = self.head[-1]
        assert isinstance(final_linear, nn.Linear)
        nn.init.xavier_uniform_(final_linear.weight, gain=0.1)
        nn.init.zeros_(final_linear.bias)

    def forward_raw(self, x: torch.Tensor) -> torch.Tensor:
        """Return pre-activation logits of shape `(B, 4)`."""
        if x.ndim != 4:
            raise ValueError(f"Expected 4D input tensor (B, C, H, W), got shape {tuple(x.shape)}.")
        if x.shape[1] != self.config.in_channels:
            raise ValueError(
                f"Expected {self.config.in_channels} input channels, got {x.shape[1]}."
            )
        if x.shape[2] != self.config.input_height or x.shape[3] != self.config.input_width:
            raise ValueError(
                f"Expected spatial size ({self.config.input_height}, {self.config.input_width}), "
                f"got ({x.shape[2]}, {x.shape[3]})."
            )
        feats = self.backbone(x)
        proj = self.spatial_proj(feats)
        return self.head(proj)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict bounded PHYSICAL commands `(B, 4)` ordered `[throttle, yaw, pitch, roll]`.

        Contractual guarantee (MEDIUM-1):
        - Throttle is ALWAYS returned in physical `[0, 1]`.
        - Yaw, pitch, and roll are ALWAYS returned in physical `[-1, 1]`.
        - For normalized representations (`V5-A`, `V5-B`), this method already performs
          `action_representation.decode(...)` internally. Consumers and runtime inference
          MUST NOT apply an external throttle decode on top of `model(x)`.
        """
        return self.config.action_representation.decode(self.forward_represented(x))

    def forward_represented(self, x: torch.Tensor) -> torch.Tensor:
        """Return commands in the INTERNAL optimization space (e.g. `[-1, 1]` for V5 throttle).

        Intended exclusively for training loss computation and diagnostics, not runtime control.
        """
        return self.config.action_representation.activate(self.forward_raw(x))

    def count_parameters(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total": int(total), "trainable": int(trainable)}

    def trace_architecture(self, batch_size: int = 1) -> dict[str, Any]:
        """Compute exact intermediate tensor shapes, parameter counts, and analytical MACs/FLOPs."""
        h, w = self.config.input_height, self.config.input_width
        c_in = self.config.in_channels
        stages: list[dict[str, Any]] = [
            {
                "stage": "input",
                "output_shape": [batch_size, c_in, h, w],
                "params": 0,
                "macs_per_sample": 0,
            }
        ]
        total_macs = 0

        for idx, block in enumerate(self.backbone, start=1):
            conv = block[0]
            assert isinstance(conv, nn.Conv2d)
            c_out = conv.out_channels
            h = (h + 2 * conv.padding[0] - conv.kernel_size[0]) // conv.stride[0] + 1
            w = (w + 2 * conv.padding[1] - conv.kernel_size[1]) // conv.stride[1] + 1
            params = sum(p.numel() for p in block.parameters())
            macs = c_in * c_out * conv.kernel_size[0] * conv.kernel_size[1] * h * w
            total_macs += macs
            stages.append({
                "stage": f"conv_block_{idx}",
                "spec": f"Conv2d({c_in}->{c_out}, k=3, s=2, p=1) + BN + SiLU",
                "output_shape": [batch_size, c_out, h, w],
                "params": int(params),
                "macs_per_sample": int(macs),
            })
            c_in = c_out

        # 1x1 spatial projection
        proj_conv = self.spatial_proj[0]
        assert isinstance(proj_conv, nn.Conv2d)
        proj_c = proj_conv.out_channels
        proj_params = sum(p.numel() for p in self.spatial_proj.parameters())
        proj_macs = c_in * proj_c * h * w
        total_macs += proj_macs
        stages.append({
            "stage": "spatial_proj_1x1",
            "spec": f"Conv2d({c_in}->{proj_c}, k=1, s=1, p=0) + BN + SiLU",
            "output_shape": [batch_size, proj_c, h, w],
            "params": int(proj_params),
            "macs_per_sample": int(proj_macs),
        })

        # Flatten
        flat_dim = proj_c * h * w
        stages.append({
            "stage": "flatten",
            "spec": "Flatten(start_dim=1) [preserves spatial layout]",
            "output_shape": [batch_size, flat_dim],
            "params": 0,
            "macs_per_sample": 0,
        })

        # FC1
        fc1 = self.head[2]
        assert isinstance(fc1, nn.Linear)
        fc1_params = sum(p.numel() for p in fc1.parameters())
        fc1_macs = fc1.in_features * fc1.out_features
        total_macs += fc1_macs
        stages.append({
            "stage": "fc_hidden",
            "spec": f"Dropout({self.config.dropout}) + Linear({fc1.in_features}->{fc1.out_features}) + SiLU",
            "output_shape": [batch_size, fc1.out_features],
            "params": int(fc1_params),
            "macs_per_sample": int(fc1_macs),
        })

        # FC2 + bounded output activations
        fc2 = self.head[5]
        assert isinstance(fc2, nn.Linear)
        fc2_params = sum(p.numel() for p in fc2.parameters())
        fc2_macs = fc2.in_features * fc2.out_features
        total_macs += fc2_macs
        stages.append({
            "stage": "output_head",
            "spec": f"Dropout({self.config.dropout}) + Linear({fc2.in_features}->{fc2.out_features}) + {self.config.action_representation.value}",
            "output_shape": [batch_size, fc2.out_features],
            "params": int(fc2_params),
            "macs_per_sample": int(fc2_macs),
        })

        param_counts = self.count_parameters()
        return {
            "architecture": self.config.architecture,
            "config": self.config.to_dict(),
            "parameters": param_counts,
            "macs_per_sample": int(total_macs),
            "flops_per_sample": int(2 * total_macs),
            "mmacs_per_sample": round(total_macs / 1e6, 3),
            "mflops_per_sample": round((2 * total_macs) / 1e6, 3),
            "fp32_weights_mib": round((param_counts["total"] * 4) / (1024**2), 3),
            "stages": stages,
        }


def apply_command_activations(logits: torch.Tensor) -> torch.Tensor:
    """Apply contractual bounded activations: sigmoid for throttle [0,1], tanh for yaw/pitch/roll [-1,1]."""
    if logits.ndim != 2 or logits.shape[1] != 4:
        raise ValueError(f"Expected raw logits of shape (B, 4), got {tuple(logits.shape)}.")
    throttle = torch.sigmoid(logits[:, 0:1])
    bipolar = torch.tanh(logits[:, 1:4])
    return torch.cat((throttle, bipolar), dim=1)


class CompactVisualEncoder(nn.Module):
    """Reusable spatial visual encoder replicating CompactCNN conv blocks + 1x1 projection + embedding.

    Produces a dense visual feature vector `(N, embedding_dim)` from RGB frames `(N, 3, H, W)`
    without passing through the 4-axis command regression head.
    """

    def __init__(
        self,
        *,
        in_channels: int = 3,
        input_height: int = 126,
        input_width: int = 224,
        conv_channels: tuple[int, ...] = DEFAULT_CONV_CHANNELS,
        proj_channels: int = 64,
        embedding_dim: int = 256,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.input_height = int(input_height)
        self.input_width = int(input_width)
        self.conv_channels = tuple(int(c) for c in conv_channels)
        self.proj_channels = int(proj_channels)
        self.embedding_dim = int(embedding_dim)
        self.dropout = float(dropout)

        blocks: list[nn.Module] = []
        c_in = self.in_channels
        for c_out in self.conv_channels:
            blocks.append(_conv_block(c_in, c_out))
            c_in = c_out
        self.backbone = nn.Sequential(*blocks)

        self.spatial_proj = nn.Sequential(
            nn.Conv2d(c_in, self.proj_channels, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(self.proj_channels),
            nn.SiLU(inplace=True),
        )

        feat_h, feat_w = _spatial_after_stride2_blocks(
            self.input_height,
            self.input_width,
            len(self.conv_channels),
        )
        self.feature_spatial_shape = (feat_h, feat_w)
        self.flatten_dim = self.proj_channels * feat_h * feat_w

        self.embed = nn.Sequential(
            nn.Flatten(start_dim=1),
            nn.Dropout(p=self.dropout),
            nn.Linear(self.flatten_dim, self.embedding_dim),
            nn.SiLU(inplace=True),
        )
        self._init_weights()

    def _init_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, mode="fan_in", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(f"Expected 4D input tensor (N, C, H, W), got shape {tuple(x.shape)}.")
        if x.shape[1] != self.in_channels:
            raise ValueError(f"Expected {self.in_channels} input channels, got {x.shape[1]}.")
        if x.shape[2] != self.input_height or x.shape[3] != self.input_width:
            raise ValueError(
                f"Expected spatial size ({self.input_height}, {self.input_width}), "
                f"got ({x.shape[2]}, {x.shape[3]})."
            )
        feats = self.backbone(x)
        proj = self.spatial_proj(feats)
        return self.embed(proj)


def build_model_from_config(
    config_dict: dict[str, Any],
    *,
    load_pretrained: bool = True,
) -> nn.Module:
    """Instantiate any registered BC neural model from its serialized model_config dictionary."""
    from neuropilot.bc.models.registry import build_model_from_config as _registry_build

    return _registry_build(config_dict, load_pretrained=load_pretrained)


__all__ = [
    "CompactCNN",
    "CompactCNNConfig",
    "CompactVisualEncoder",
    "DEFAULT_CONV_CHANNELS",
    "apply_command_activations",
    "build_model_from_config",
]
