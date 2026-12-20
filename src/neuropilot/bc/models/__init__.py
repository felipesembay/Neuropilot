"""Behavioral Cloning neural architectures and unified model registry (BC-01..BC-05)."""

from neuropilot.bc.models.cnn import (
    DEFAULT_CONV_CHANNELS,
    CompactCNN,
    CompactCNNConfig,
    CompactVisualEncoder,
    apply_command_activations,
)
from neuropilot.bc.models.cnn_gru import (
    SUPPORTED_TEMPORAL_SEQ_LENGTHS,
    CompactCNNGRU,
    CompactCNNGRUConfig,
)
from neuropilot.bc.models.cnn_lstm import (
    CompactCNNLSTM,
    CompactCNNLSTMConfig,
)
from neuropilot.bc.models.mobilenet import (
    DEFAULT_MOBILENET_TRAINABLE_FROM_BLOCK,
    MOBILENET_V3_SMALL_NUM_BLOCKS,
    MobileNetV3SmallBC,
    MobileNetV3SmallBCConfig,
)
from neuropilot.bc.models.registry import (
    ArchitectureSpec,
    BCModelConfig,
    build_model_from_config,
    estimate_model_macs_flops,
    get_architecture_spec,
    get_model_input_shape,
    get_model_sequence_length,
    list_registered_architectures,
    parse_model_config,
    resolve_architecture_name,
)
from neuropilot.bc.models.resnet import (
    DEFAULT_RESNET18_TRAINABLE_STAGES,
    FREEZE_POLICIES,
    IMAGENET_NORM_MEAN,
    IMAGENET_NORM_STD,
    RESNET18_STAGES,
    ResNet18BC,
    ResNet18BCConfig,
)

__all__ = [
    "ArchitectureSpec",
    "BCModelConfig",
    "CompactCNN",
    "CompactCNNConfig",
    "CompactCNNGRU",
    "CompactCNNGRUConfig",
    "CompactCNNLSTM",
    "CompactCNNLSTMConfig",
    "CompactVisualEncoder",
    "DEFAULT_CONV_CHANNELS",
    "DEFAULT_MOBILENET_TRAINABLE_FROM_BLOCK",
    "DEFAULT_RESNET18_TRAINABLE_STAGES",
    "FREEZE_POLICIES",
    "IMAGENET_NORM_MEAN",
    "IMAGENET_NORM_STD",
    "MOBILENET_V3_SMALL_NUM_BLOCKS",
    "MobileNetV3SmallBC",
    "MobileNetV3SmallBCConfig",
    "RESNET18_STAGES",
    "ResNet18BC",
    "ResNet18BCConfig",
    "SUPPORTED_TEMPORAL_SEQ_LENGTHS",
    "apply_command_activations",
    "build_model_from_config",
    "estimate_model_macs_flops",
    "get_architecture_spec",
    "get_model_input_shape",
    "get_model_sequence_length",
    "list_registered_architectures",
    "parse_model_config",
    "resolve_architecture_name",
]
