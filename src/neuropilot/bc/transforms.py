"""Tensor conversion and Train-only channel normalization for Behavioral Cloning."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import torch

IMAGENET_RGB_MEAN: tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_RGB_STD: tuple[float, float, float] = (0.229, 0.224, 0.225)
IMAGENET_NORMALIZATION_POLICIES: frozenset[str] = frozenset({"imagenet", "imagenet_official"})


@dataclass(frozen=True)
class RGBNormalizer:
    """Channel-wise RGB standardization computed strictly on the training split (values in [0, 1])."""

    mean: tuple[float, float, float]
    std: tuple[float, float, float]

    def __post_init__(self) -> None:
        if len(self.mean) != 3 or len(self.std) != 3:
            raise ValueError("RGBNormalizer requires exactly 3 channels (R, G, B).")
        for m, s in zip(self.mean, self.std):
            if not (0.0 <= float(m) <= 1.0):
                raise ValueError(f"RGB mean out of [0, 1] range: {m}")
            if not (float(s) > 1e-6):
                raise ValueError(f"RGB std must be strictly positive: {s}")

    def to_dict(self) -> dict[str, list[float]]:
        return {
            "mean": [round(float(x), 6) for x in self.mean],
            "std": [round(float(x), 6) for x in self.std],
            "computed_on": "train_only",
            "scale": "0_to_1_rgb",
        }

    @classmethod
    def from_dict(cls, data: dict) -> "RGBNormalizer":
        return cls(
            mean=tuple(float(x) for x in data["mean"]),
            std=tuple(float(x) for x in data["std"]),
        )


def rgb_uint8_to_tensor(
    frame_or_seq: np.ndarray,
    normalizer: RGBNormalizer | None = None,
) -> torch.Tensor:
    """Convert uint8 RGB array `[H, W, 3]` or `[T, H, W, 3]` to float32 tensor `[3, H, W]` or `[T, 3, H, W]`."""
    if frame_or_seq.dtype != np.uint8:
        raise ValueError(f"Expected uint8 RGB array, got dtype={frame_or_seq.dtype}.")
    if frame_or_seq.ndim == 3:
        if frame_or_seq.shape[-1] != 3:
            raise ValueError(f"Expected [H, W, 3] RGB frame, got shape={frame_or_seq.shape}.")
        # Copy ensures contiguous writable array (safe with read-only mmap).
        arr = np.ascontiguousarray(frame_or_seq.transpose(2, 0, 1))
        tensor = torch.from_numpy(arr).to(dtype=torch.float32).div_(255.0)
        if normalizer is not None:
            mean = torch.tensor(normalizer.mean, dtype=torch.float32).view(3, 1, 1)
            std = torch.tensor(normalizer.std, dtype=torch.float32).view(3, 1, 1)
            tensor = (tensor - mean) / std
        return tensor
    if frame_or_seq.ndim == 4:
        if frame_or_seq.shape[-1] != 3:
            raise ValueError(f"Expected [T, H, W, 3] RGB sequence, got shape={frame_or_seq.shape}.")
        arr = np.ascontiguousarray(frame_or_seq.transpose(0, 3, 1, 2))
        tensor = torch.from_numpy(arr).to(dtype=torch.float32).div_(255.0)
        if normalizer is not None:
            mean = torch.tensor(normalizer.mean, dtype=torch.float32).view(1, 3, 1, 1)
            std = torch.tensor(normalizer.std, dtype=torch.float32).view(1, 3, 1, 1)
            tensor = (tensor - mean) / std
        return tensor
    raise ValueError(f"Expected 3D or 4D RGB array, got shape={frame_or_seq.shape}.")


def compute_rgb_stats_from_arrays(arrays: Sequence[np.ndarray]) -> RGBNormalizer:
    """Compute exact float64 channel mean and std over training-split uint8 `[N, H, W, 3]` arrays."""
    sum_rgb = np.zeros(3, dtype=np.float64)
    sum_sq_rgb = np.zeros(3, dtype=np.float64)
    total_pixels = 0

    for arr in arrays:
        if arr.ndim != 4 or arr.shape[-1] != 3 or arr.dtype != np.uint8:
            raise ValueError(f"Expected [N, H, W, 3] uint8 array, got shape={arr.shape}, dtype={arr.dtype}")
        # Small chunks + int64 accumulation avoid large float64 temporaries under tight host RAM.
        n = arr.shape[0]
        chunk = 64
        for start in range(0, n, chunk):
            block = arr[start : start + chunk].astype(np.int64, copy=False)
            sum_rgb += block.sum(axis=(0, 1, 2), dtype=np.int64) / 255.0
            sum_sq_rgb += np.square(block).sum(axis=(0, 1, 2), dtype=np.int64) / (255.0 * 255.0)
            total_pixels += block.shape[0] * block.shape[1] * block.shape[2]

    if total_pixels == 0:
        raise ValueError("Cannot compute RGB normalization stats on zero training pixels.")

    mean = sum_rgb / total_pixels
    var = np.maximum(0.0, (sum_sq_rgb / total_pixels) - np.square(mean))
    std = np.sqrt(var)
    return RGBNormalizer(
        mean=(float(mean[0]), float(mean[1]), float(mean[2])),
        std=(float(std[0]), float(std[1]), float(std[2])),
    )


IMAGENET_NORMALIZER = RGBNormalizer(mean=IMAGENET_RGB_MEAN, std=IMAGENET_RGB_STD)


def resolve_normalizer(
    policy: str,
    manifest_normalization: Mapping[str, Any] | None = None,
) -> tuple[RGBNormalizer, dict[str, Any]]:
    """Resolve the exact RGBNormalizer and provenance dict for a given normalization policy."""
    pol = str(policy).strip()
    if pol in IMAGENET_NORMALIZATION_POLICIES:
        meta = {
            "mean": list(IMAGENET_RGB_MEAN),
            "std": list(IMAGENET_RGB_STD),
            "computed_on": "imagenet1k_official",
            "scale": "0_to_1_rgb",
            "policy": pol,
        }
        return IMAGENET_NORMALIZER, meta
    if manifest_normalization is None:
        raise ValueError(
            f"Normalization policy {pol!r} requires snapshot manifest normalization statistics."
        )
    norm = RGBNormalizer.from_dict(dict(manifest_normalization))
    meta = {
        **dict(manifest_normalization),
        "policy": pol,
    }
    return norm, meta
