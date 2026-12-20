"""Reusable Behavioral Cloning model registry, config parser, and MACs/FLOPs profiler (E05-I5/I6)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Type, Union

import torch
from torch import nn

from neuropilot.bc.models.cnn import CompactCNN, CompactCNNConfig
from neuropilot.bc.models.cnn_gru import CompactCNNGRU, CompactCNNGRUConfig
from neuropilot.bc.models.cnn_lstm import CompactCNNLSTM, CompactCNNLSTMConfig
from neuropilot.bc.models.mobilenet import MobileNetV3SmallBC, MobileNetV3SmallBCConfig
from neuropilot.bc.models.resnet import ResNet18BC, ResNet18BCConfig

BCModelConfig = Union[
    CompactCNNConfig,
    ResNet18BCConfig,
    MobileNetV3SmallBCConfig,
    CompactCNNGRUConfig,
    CompactCNNLSTMConfig,
]


@dataclass(frozen=True)
class ArchitectureSpec:
    name: str
    experiment_id: str
    config_cls: Type[Any]
    model_cls: Type[nn.Module]
    temporal: bool
    supports_pretrained: bool
    default_normalization_policy: str


_REGISTRY: dict[str, ArchitectureSpec] = {
    "CompactCNN": ArchitectureSpec(
        name="CompactCNN",
        experiment_id="BC-01",
        config_cls=CompactCNNConfig,
        model_cls=CompactCNN,
        temporal=False,
        supports_pretrained=False,
        default_normalization_policy="official_snapshot_v3_train_only",
    ),
    "ResNet18BC": ArchitectureSpec(
        name="ResNet18BC",
        experiment_id="BC-02",
        config_cls=ResNet18BCConfig,
        model_cls=ResNet18BC,
        temporal=False,
        supports_pretrained=True,
        default_normalization_policy="imagenet_official",
    ),
    "MobileNetV3SmallBC": ArchitectureSpec(
        name="MobileNetV3SmallBC",
        experiment_id="BC-03",
        config_cls=MobileNetV3SmallBCConfig,
        model_cls=MobileNetV3SmallBC,
        temporal=False,
        supports_pretrained=True,
        default_normalization_policy="imagenet_official",
    ),
    "CompactCNNGRU": ArchitectureSpec(
        name="CompactCNNGRU",
        experiment_id="BC-04",
        config_cls=CompactCNNGRUConfig,
        model_cls=CompactCNNGRU,
        temporal=True,
        supports_pretrained=False,
        default_normalization_policy="official_snapshot_v3_train_only",
    ),
    "CompactCNNLSTM": ArchitectureSpec(
        name="CompactCNNLSTM",
        experiment_id="BC-05",
        config_cls=CompactCNNLSTMConfig,
        model_cls=CompactCNNLSTM,
        temporal=True,
        supports_pretrained=False,
        default_normalization_policy="official_snapshot_v3_train_only",
    ),
}

_ALIASES: dict[str, str] = {
    "compactcnn": "CompactCNN",
    "bc-01": "CompactCNN",
    "resnet18": "ResNet18BC",
    "resnet18bc": "ResNet18BC",
    "bc-02": "ResNet18BC",
    "mobilenetv3": "MobileNetV3SmallBC",
    "mobilenetv3small": "MobileNetV3SmallBC",
    "mobilenetv3smallbc": "MobileNetV3SmallBC",
    "mobilenet_v3_small": "MobileNetV3SmallBC",
    "bc-03": "MobileNetV3SmallBC",
    "compactcnngru": "CompactCNNGRU",
    "cnn_gru": "CompactCNNGRU",
    "bc-04": "CompactCNNGRU",
    "compactcnnlstm": "CompactCNNLSTM",
    "cnn_lstm": "CompactCNNLSTM",
    "bc-05": "CompactCNNLSTM",
}


def resolve_architecture_name(name: str) -> str:
    """Resolve canonical registered architecture name (strictly rejecting unknown names)."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"Invalid architecture name: {name!r}")
    if name in _REGISTRY:
        return name
    key = name.strip().lower()
    if key in _ALIASES:
        return _ALIASES[key]
    raise ValueError(
        f"Unsupported BC model architecture {name!r}. Registered architectures: {sorted(_REGISTRY.keys())}."
    )


def get_architecture_spec(name: str) -> ArchitectureSpec:
    return _REGISTRY[resolve_architecture_name(name)]


def list_registered_architectures() -> tuple[str, ...]:
    return tuple(_REGISTRY.keys())


def parse_model_config(raw: Mapping[str, Any] | BCModelConfig) -> BCModelConfig:
    """Parse and validate a model configuration dictionary into the matching frozen dataclass."""
    if isinstance(
        raw,
        (
            CompactCNNConfig,
            ResNet18BCConfig,
            MobileNetV3SmallBCConfig,
            CompactCNNGRUConfig,
            CompactCNNLSTMConfig,
        ),
    ):
        return raw
    if not isinstance(raw, Mapping):
        raise ValueError(f"Model configuration must be a mapping or config dataclass, got {type(raw).__name__}.")
    canonical = resolve_architecture_name(str(raw.get("architecture", "CompactCNN")))
    spec = _REGISTRY[canonical]
    normalized = dict(raw)
    normalized["architecture"] = canonical
    return spec.config_cls.from_dict(normalized)


def build_model_from_config(
    config_or_dict: Mapping[str, Any] | BCModelConfig,
    *,
    load_pretrained: bool = True,
) -> nn.Module:
    """Instantiate any registered BC model from its config dataclass or serialized dict.

    Set `load_pretrained=False` when reconstructing a model before calling `load_state_dict`
    from a saved checkpoint so offline checkpoint loading never triggers network access.
    """
    cfg = parse_model_config(config_or_dict)
    spec = _REGISTRY[cfg.architecture]
    if spec.supports_pretrained:
        return spec.model_cls(cfg, load_pretrained=load_pretrained)  # type: ignore[call-arg]
    return spec.model_cls(cfg)


def get_model_sequence_length(model_or_config: Any) -> int:
    """Return expected temporal sequence length `T` (1 for single-frame models, T>=4 for recurrent)."""
    cfg = getattr(model_or_config, "config", model_or_config)
    return int(getattr(cfg, "sequence_length", 1))


def get_model_input_shape(model_or_config: Any, batch_size: int = 1) -> tuple[int, ...]:
    """Return canonical input tensor shape `(B, C, H, W)` or `(B, T, C, H, W)`."""
    cfg = getattr(model_or_config, "config", model_or_config)
    seq_len = int(getattr(cfg, "sequence_length", 1))
    if seq_len == 1:
        return (batch_size, int(cfg.in_channels), int(cfg.input_height), int(cfg.input_width))
    return (batch_size, seq_len, int(cfg.in_channels), int(cfg.input_height), int(cfg.input_width))


def estimate_model_macs_flops(
    model: nn.Module,
    input_shape: tuple[int, ...],
) -> dict[str, int]:
    """Measure exact per-forward MACs and FLOPs (2 * MACs) via non-invasive forward hooks.

    Counts Conv2d (including depthwise/grouped), Linear, GRU (3 gates), and LSTM (4 gates).
    """
    total_macs = 0
    handles: list[Any] = []

    def _conv2d_hook(mod: nn.Conv2d, _inp: Any, out: torch.Tensor) -> None:
        nonlocal total_macs
        # out shape: (N, C_out, H_out, W_out)
        n_items = int(out.shape[0])
        c_out = int(out.shape[1])
        h_out = int(out.shape[2])
        w_out = int(out.shape[3])
        kh, kw = mod.kernel_size
        c_in_per_group = mod.in_channels // mod.groups
        total_macs += n_items * c_out * h_out * w_out * c_in_per_group * kh * kw

    def _linear_hook(mod: nn.Linear, inp: tuple[torch.Tensor, ...], _out: torch.Tensor) -> None:
        nonlocal total_macs
        x = inp[0]
        n_rows = int(x.numel() // mod.in_features)
        total_macs += n_rows * mod.in_features * mod.out_features

    def _gru_hook(mod: nn.GRU, inp: tuple[torch.Tensor, ...], _out: Any) -> None:
        nonlocal total_macs
        x = inp[0]
        bsz, seq_len = (int(x.shape[0]), int(x.shape[1])) if mod.batch_first else (int(x.shape[1]), int(x.shape[0]))
        num_dirs = 2 if mod.bidirectional else 1
        in_sz = mod.input_size
        h_sz = mod.hidden_size
        for layer_idx in range(mod.num_layers):
            layer_in = in_sz if layer_idx == 0 else h_sz * num_dirs
            # 3 gates (r, z, n): input-to-hidden + hidden-to-hidden
            total_macs += bsz * seq_len * num_dirs * 3 * h_sz * (layer_in + h_sz)

    def _lstm_hook(mod: nn.LSTM, inp: tuple[torch.Tensor, ...], _out: Any) -> None:
        nonlocal total_macs
        x = inp[0]
        bsz, seq_len = (int(x.shape[0]), int(x.shape[1])) if mod.batch_first else (int(x.shape[1]), int(x.shape[0]))
        num_dirs = 2 if mod.bidirectional else 1
        in_sz = mod.input_size
        h_sz = mod.hidden_size
        for layer_idx in range(mod.num_layers):
            layer_in = in_sz if layer_idx == 0 else h_sz * num_dirs
            # 4 gates (i, f, g, o): input-to-hidden + hidden-to-hidden
            total_macs += bsz * seq_len * num_dirs * 4 * h_sz * (layer_in + h_sz)

    for module in model.modules():
        if isinstance(module, nn.Conv2d):
            handles.append(module.register_forward_hook(_conv2d_hook))
        elif isinstance(module, nn.Linear):
            handles.append(module.register_forward_hook(_linear_hook))
        elif isinstance(module, nn.GRU):
            handles.append(module.register_forward_hook(_gru_hook))
        elif isinstance(module, nn.LSTM):
            handles.append(module.register_forward_hook(_lstm_hook))

    was_training = model.training
    try:
        param = next(model.parameters(), None)
        dev = param.device if param is not None else torch.device("cpu")
        dtype = param.dtype if (param is not None and param.is_floating_point()) else torch.float32
        dummy = torch.zeros(input_shape, device=dev, dtype=dtype)
        model.eval()
        with torch.no_grad():
            _ = model(dummy)
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)

    return {
        "macs": int(total_macs),
        "flops": int(2 * total_macs),
    }


__all__ = [
    "ArchitectureSpec",
    "BCModelConfig",
    "build_model_from_config",
    "estimate_model_macs_flops",
    "get_architecture_spec",
    "get_model_input_shape",
    "get_model_sequence_length",
    "list_registered_architectures",
    "parse_model_config",
    "resolve_architecture_name",
]
