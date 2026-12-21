"""Exact training-equivalent visual preprocessing and strict causal temporal window buffer (E06-I1)."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np
from PIL import Image
import torch

from neuropilot.bc.transforms import RGBNormalizer, rgb_uint8_to_tensor
from neuropilot.pilot.contracts import PilotSafetyError


@dataclass(frozen=True)
class PreprocessedInput:
    """Tensor ready for batch-size-1 model input with causal context verification."""

    tensor: torch.Tensor  # (1, 3, H, W) for T=1 or (1, T, 3, H, W) for T>1
    context_ready: bool
    sequence_length: int
    frame_timestamps_ns: tuple[int, ...]


class FramePreprocessor:
    """Reproduces the exact BC training preprocessing pipeline without extra filters or augmentations.

    - RGB channel order (`uint8` -> `float32 / 255.0` -> checkpoint-specific `RGBNormalizer`).
    - Resizes ONLY when the incoming frame does not already match `(input_height, input_width)`,
      using bilinear interpolation (`PIL.Image.Resampling.BILINEAR`) matching `snapshot.py`'s
      `scale=W:H:flags=bilinear`.
    - For temporal models (`T > 1`), maintains a strictly causal ring buffer of past/present
      frames: never pads or fills missing context with future frames, and rejects timestamp
      regressions.
    """

    def __init__(
        self,
        *,
        input_height: int,
        input_width: int,
        normalizer: RGBNormalizer,
        sequence_length: int = 1,
    ) -> None:
        if input_height <= 0 or input_width <= 0:
            raise ValueError(f"Invalid target resolution: {input_height}x{input_width}")
        if sequence_length < 1:
            raise ValueError(f"sequence_length must be >= 1, got {sequence_length}")
        self.input_height = int(input_height)
        self.input_width = int(input_width)
        self.normalizer = normalizer
        self.sequence_length = int(sequence_length)
        self._buffer: deque[tuple[int, np.ndarray]] = deque(maxlen=self.sequence_length)
        self._last_capture_ns: int | None = None

    def reset(self) -> None:
        """Clear causal temporal buffer (e.g., on capture restart or segment break)."""
        self._buffer.clear()
        self._last_capture_ns = None

    def prepare_rgb_uint8(self, frame_rgb_uint8: np.ndarray) -> np.ndarray:
        """Validate RGB uint8 array and resize bilinearly ONLY if dimensions differ from model input."""
        if not isinstance(frame_rgb_uint8, np.ndarray):
            raise PilotSafetyError(f"Expected numpy ndarray frame, got {type(frame_rgb_uint8).__name__}")
        if frame_rgb_uint8.dtype != np.uint8:
            raise PilotSafetyError(f"Expected uint8 RGB frame, got dtype={frame_rgb_uint8.dtype}")
        if frame_rgb_uint8.ndim != 3 or frame_rgb_uint8.shape[2] != 3:
            raise PilotSafetyError(f"Expected [H, W, 3] RGB frame, got shape={frame_rgb_uint8.shape}")
        h, w, _ = frame_rgb_uint8.shape
        if h == self.input_height and w == self.input_width:
            return frame_rgb_uint8
        pil = Image.fromarray(frame_rgb_uint8, mode="RGB")
        resized = pil.resize((self.input_width, self.input_height), resample=Image.Resampling.BILINEAR)
        return np.asarray(resized, dtype=np.uint8)

    def push_and_build(self, frame_rgb_uint8: np.ndarray, *, capture_ns: int) -> PreprocessedInput | None:
        """Push a frame into the causal buffer and return a batch-size-1 tensor once causal context is full.

        Returns `None` when `sequence_length > 1` and fewer than `T` past/present frames have
        arrived yet (never fabricates or pads missing frames).
        """
        ts = int(capture_ns)
        if self._last_capture_ns is not None and ts < self._last_capture_ns:
            raise PilotSafetyError(
                f"Causal timestamp regression in preprocessor: {ts} < previous {self._last_capture_ns}."
            )
        self._last_capture_ns = ts

        resized = self.prepare_rgb_uint8(frame_rgb_uint8)
        self._buffer.append((ts, resized))

        if len(self._buffer) < self.sequence_length:
            return None

        timestamps = tuple(item[0] for item in self._buffer)
        if self.sequence_length == 1:
            t_chw = rgb_uint8_to_tensor(resized, normalizer=self.normalizer)
            tensor = t_chw.unsqueeze(0)  # (1, 3, H, W)
        else:
            seq_np = np.stack([item[1] for item in self._buffer], axis=0)  # (T, H, W, 3)
            t_tchw = rgb_uint8_to_tensor(seq_np, normalizer=self.normalizer)
            tensor = t_tchw.unsqueeze(0)  # (1, T, 3, H, W)

        return PreprocessedInput(
            tensor=tensor,
            context_ready=True,
            sequence_length=self.sequence_length,
            frame_timestamps_ns=timestamps,
        )
