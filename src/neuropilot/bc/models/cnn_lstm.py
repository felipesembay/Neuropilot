"""BC-05 CompactCNN + LSTM architecture for causal temporal Behavioral Cloning (E05-I5/I6).

Structurally equivalent to BC-04 (CompactCNN + GRU), replacing only the unidirectional GRU
with a unidirectional 1-layer LSTM (`hidden_size=128`) while keeping the identical visual
encoder, 256-d embedding, regression head, resolution, and causal sequence contract.

Recurrent hidden and cell states `(h_0, c_0)` are ALWAYS initialized to zero per independent
sequence and are never carried across sessions, cuts, or segments.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import torch
from torch import nn

from neuropilot.bc.config import TARGET_ORDER, TARGET_RANGES
from neuropilot.bc.models.cnn import (
    DEFAULT_CONV_CHANNELS,
    CompactVisualEncoder,
    apply_command_activations,
)
from neuropilot.bc.models.cnn_gru import SUPPORTED_TEMPORAL_SEQ_LENGTHS


@dataclass(frozen=True)
class CompactCNNLSTMConfig:
    """Serializable configuration for BC-05 CompactCNN + LSTM."""

    architecture: str = "CompactCNNLSTM"
    model_version: str = "1.0"
    in_channels: int = 3
    input_height: int = 126
    input_width: int = 224
    sequence_length: int = 8
    conv_channels: tuple[int, ...] = DEFAULT_CONV_CHANNELS
    proj_channels: int = 64
    embedding_dim: int = 256
    hidden_size: int = 128
    num_layers: int = 1
    bidirectional: bool = False
    dropout: float = 0.1
    num_outputs: int = 4

    def __post_init__(self) -> None:
        if self.architecture != "CompactCNNLSTM":
            raise ValueError(f"Unsupported architecture: {self.architecture!r}")
        if self.in_channels <= 0 or self.input_height <= 0 or self.input_width <= 0:
            raise ValueError(
                f"Invalid input shape: ({self.in_channels}, {self.input_height}, {self.input_width})"
            )
        if type(self.sequence_length) is not int or self.sequence_length not in SUPPORTED_TEMPORAL_SEQ_LENGTHS:
            raise ValueError(
                f"CompactCNNLSTM sequence_length must be in {SUPPORTED_TEMPORAL_SEQ_LENGTHS}, got {self.sequence_length!r}"
            )
        if len(self.conv_channels) != 5 or any(int(c) <= 0 for c in self.conv_channels):
            raise ValueError(f"CompactCNNLSTM requires exactly 5 positive conv channels, got {self.conv_channels!r}")
        if self.proj_channels <= 0 or self.embedding_dim <= 0 or self.hidden_size <= 0:
            raise ValueError("proj_channels, embedding_dim, and hidden_size must be positive.")
        if type(self.num_layers) is not int or self.num_layers <= 0:
            raise ValueError(f"num_layers must be positive int, got {self.num_layers!r}")
        if self.bidirectional:
            raise ValueError("Bidirectional LSTM is forbidden: temporal policy must be strictly causal.")
        if not (0.0 <= float(self.dropout) < 1.0):
            raise ValueError(f"dropout must be in [0, 1), got {self.dropout!r}")
        if self.num_outputs != 4:
            raise ValueError(f"BC-05 requires exactly 4 outputs {TARGET_ORDER}, got {self.num_outputs}")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["conv_channels"] = list(self.conv_channels)
        d["target_order"] = list(TARGET_ORDER)
        d["target_ranges"] = {k: list(v) for k, v in TARGET_RANGES.items()}
        d["output_activations"] = {
            "throttle": "sigmoid",
            "yaw": "tanh",
            "pitch": "tanh",
            "roll": "tanh",
        }
        d["pretrained"] = False
        d["causal"] = True
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "CompactCNNLSTMConfig":
        return cls(
            architecture=str(data.get("architecture", "CompactCNNLSTM")),
            model_version=str(data.get("model_version", "1.0")),
            in_channels=int(data.get("in_channels", 3)),
            input_height=int(data.get("input_height", 126)),
            input_width=int(data.get("input_width", 224)),
            sequence_length=int(data.get("sequence_length", 8)),
            conv_channels=tuple(int(c) for c in data.get("conv_channels", DEFAULT_CONV_CHANNELS)),
            proj_channels=int(data.get("proj_channels", 64)),
            embedding_dim=int(data.get("embedding_dim", 256)),
            hidden_size=int(data.get("hidden_size", 128)),
            num_layers=int(data.get("num_layers", 1)),
            bidirectional=bool(data.get("bidirectional", False)),
            dropout=float(data.get("dropout", 0.1)),
            num_outputs=int(data.get("num_outputs", 4)),
        )


class CompactCNNLSTM(nn.Module):
    """Shared CompactVisualEncoder + unidirectional LSTM + bounded 4-axis regression head."""

    def __init__(self, config: CompactCNNLSTMConfig | None = None) -> None:
        super().__init__()
        self.config = config or CompactCNNLSTMConfig()
        self.encoder = CompactVisualEncoder(
            in_channels=self.config.in_channels,
            input_height=self.config.input_height,
            input_width=self.config.input_width,
            conv_channels=self.config.conv_channels,
            proj_channels=self.config.proj_channels,
            embedding_dim=self.config.embedding_dim,
            dropout=self.config.dropout,
        )
        self.lstm = nn.LSTM(
            input_size=self.config.embedding_dim,
            hidden_size=self.config.hidden_size,
            num_layers=self.config.num_layers,
            batch_first=True,
            bidirectional=False,
            dropout=self.config.dropout if self.config.num_layers > 1 else 0.0,
        )
        self.head = nn.Sequential(
            nn.Dropout(p=self.config.dropout),
            nn.Linear(self.config.hidden_size, self.config.num_outputs),
        )
        self._init_temporal_and_head()

    def _init_temporal_and_head(self) -> None:
        h = self.config.hidden_size
        for name, param in self.lstm.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param)
            elif "bias" in name:
                nn.init.zeros_(param)
                # Standard forget-gate bias initialization (+1.0) aids temporal gradient flow.
                with torch.no_grad():
                    param[h : 2 * h].fill_(1.0)
        final_linear = self.head[-1]
        assert isinstance(final_linear, nn.Linear)
        nn.init.xavier_uniform_(final_linear.weight, gain=0.1)
        nn.init.zeros_(final_linear.bias)

    def encode_frames(self, frames: torch.Tensor) -> torch.Tensor:
        """Encode single frames `(N, 3, H, W)` into visual feature embeddings `(N, embedding_dim)`."""
        return self.encoder(frames)

    def forward_from_embeddings(self, seq_embeddings: torch.Tensor) -> torch.Tensor:
        """Run unidirectional LSTM (fresh zero state) + regression head on `(B, T, embedding_dim)`."""
        if seq_embeddings.ndim != 3:
            raise ValueError(
                f"Expected 3D sequence embeddings (B, T, D), got shape {tuple(seq_embeddings.shape)}."
            )
        if seq_embeddings.shape[2] != self.config.embedding_dim:
            raise ValueError(
                f"Expected embedding_dim={self.config.embedding_dim}, got {seq_embeddings.shape[2]}."
            )
        # Explicitly pass None so (h_0, c_0) always reset to zero per independent sequence.
        lstm_out, _ = self.lstm(seq_embeddings, None)
        last_hidden = lstm_out[:, -1, :]
        logits = self.head(last_hidden)
        return apply_command_activations(logits)

    def forward_raw(self, x: torch.Tensor) -> torch.Tensor:
        """Return pre-activation logits `(B, 4)` from causal sequence `(B, T, 3, H, W)`."""
        if x.ndim != 5:
            raise ValueError(f"Expected 5D input tensor (B, T, C, H, W), got shape {tuple(x.shape)}.")
        bsz, seq_len, ch, h, w = x.shape
        if seq_len != self.config.sequence_length:
            raise ValueError(
                f"Expected sequence_length={self.config.sequence_length}, got T={seq_len}."
            )
        if ch != self.config.in_channels or h != self.config.input_height or w != self.config.input_width:
            raise ValueError(
                f"Expected frame shape ({self.config.in_channels}, {self.config.input_height}, {self.config.input_width}), "
                f"got ({ch}, {h}, {w})."
            )
        flat_frames = x.reshape(bsz * seq_len, ch, h, w)
        emb = self.encoder(flat_frames).reshape(bsz, seq_len, self.config.embedding_dim)
        lstm_out, _ = self.lstm(emb, None)
        return self.head(lstm_out[:, -1, :])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict bounded continuous commands `(B, 4)` ordered `[throttle, yaw, pitch, roll]`."""
        return apply_command_activations(self.forward_raw(x))

    def count_parameters(self) -> dict[str, int]:
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        encoder_params = sum(p.numel() for p in self.encoder.parameters())
        temporal_params = sum(p.numel() for p in self.lstm.parameters())
        head_params = sum(p.numel() for p in self.head.parameters())
        return {
            "total": int(total),
            "trainable": int(trainable),
            "frozen": int(total - trainable),
            "encoder": int(encoder_params),
            "temporal": int(temporal_params),
            "head": int(head_params),
        }

    def trace_architecture(self, batch_size: int = 1) -> dict[str, Any]:
        """Compute exact intermediate shapes, parameter counts, and MACs/FLOPs for full window T."""
        from neuropilot.bc.models.registry import estimate_model_macs_flops

        t = self.config.sequence_length
        input_shape = (batch_size, t, self.config.in_channels, self.config.input_height, self.config.input_width)
        profile = estimate_model_macs_flops(self, (1, t, self.config.in_channels, self.config.input_height, self.config.input_width))
        param_counts = self.count_parameters()
        return {
            "architecture": self.config.architecture,
            "model_version": self.config.model_version,
            "sequence_length": t,
            "input_shape": list(input_shape),
            "config": self.config.to_dict(),
            "parameters": param_counts,
            "macs_per_sample": int(profile["macs"]),
            "flops_per_sample": int(profile["flops"]),
            "mmacs_per_sample": round(profile["macs"] / 1e6, 3),
            "mflops_per_sample": round(profile["flops"] / 1e6, 3),
            "fp32_weights_mib": round((param_counts["total"] * 4) / (1024**2), 3),
            "stages": [
                {"stage": "input_sequence", "output_shape": list(input_shape)},
                {
                    "stage": "shared_visual_encoder",
                    "output_shape": [batch_size, t, self.config.embedding_dim],
                    "params": param_counts["encoder"],
                },
                {
                    "stage": "unidirectional_lstm",
                    "output_shape": [batch_size, t, self.config.hidden_size],
                    "params": param_counts["temporal"],
                },
                {
                    "stage": "last_step_head",
                    "output_shape": [batch_size, self.config.num_outputs],
                    "params": param_counts["head"],
                },
            ],
        }


__all__ = [
    "CompactCNNLSTM",
    "CompactCNNLSTMConfig",
]
