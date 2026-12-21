"""Real-time batch-size-1 inference engine obeying the official physical output contract (E06-I1)."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Any, Sequence

import numpy as np
import torch

from neuropilot.pilot.contracts import InferenceOutput, PhysicalCommand, PilotSafetyError
from neuropilot.pilot.model_loader import LoadedPilotModel
from neuropilot.pilot.preprocessing import FramePreprocessor


@dataclass(frozen=True)
class EngineBenchmarkSummary:
    checkpoint_id: str
    architecture: str
    device: str
    precision: str
    iterations: int
    preprocess_ms: dict[str, float]
    h2d_ms: dict[str, float]
    inference_ms: dict[str, float]
    postprocess_ms: dict[str, float]
    total_ms: dict[str, float]
    effective_hz: float
    vram_allocated_mib: float | None
    vram_reserved_mib: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "checkpoint_id": self.checkpoint_id,
            "architecture": self.architecture,
            "device": self.device,
            "precision": self.precision,
            "iterations": self.iterations,
            "preprocess_ms": self.preprocess_ms,
            "h2d_ms": self.h2d_ms,
            "inference_ms": self.inference_ms,
            "postprocess_ms": self.postprocess_ms,
            "total_ms": self.total_ms,
            "effective_hz": round(self.effective_hz, 2),
            "vram_allocated_mib": self.vram_allocated_mib,
            "vram_reserved_mib": self.vram_reserved_mib,
        }


def _percentiles(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0, "p99": 0.0, "max": 0.0}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "mean": round(float(np.mean(arr)), 4),
        "p50": round(float(np.percentile(arr, 50)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
        "p99": round(float(np.percentile(arr, 99)), 4),
        "max": round(float(np.max(arr)), 4),
    }


class RealTimeInferenceEngine:
    """Single-model real-time inference engine (`batch_size=1`, `model.eval()`, `torch.inference_mode()`).

    Contractual guarantees (MEDIUM-1 / E06-I1):
    - Uses `model(x)` directly from `load_model_from_checkpoint()`.
    - NEVER applies an external inverse transform to throttle (V5-A/V5-B already decode inside
      `CompactCNN.forward()`).
    - Validates finiteness and physical bounds `[0, 1]` / `[-1, 1]` on every output.
    - Default precision is FP32 (numerical equivalence reference). FP16 AMP is optional on CUDA.
    """

    def __init__(
        self,
        loaded: LoadedPilotModel,
        *,
        precision: str = "fp32",
    ) -> None:
        if precision not in ("fp32", "fp16_amp"):
            raise ValueError(f"Unsupported precision: {precision!r}")
        if precision == "fp16_amp" and loaded.device.type != "cuda":
            raise ValueError("fp16_amp precision requires a CUDA device.")
        if (
            loaded.contract.get("public_output_space") != "physical"
            or loaded.contract.get("forward_returns_physical") is not True
            or loaded.contract.get("apply_external_throttle_decode") is not False
        ):
            raise PilotSafetyError(f"Refusing to run engine with invalid contract: {loaded.contract}")

        self.loaded = loaded
        self.model = loaded.model
        self.model.eval()
        self.device = loaded.device
        self.precision = precision
        self.use_amp = bool(precision == "fp16_amp" and self.device.type == "cuda")
        self.preprocessor = FramePreprocessor(
            input_height=loaded.descriptor.input_height,
            input_width=loaded.descriptor.input_width,
            normalizer=loaded.normalizer,
            sequence_length=loaded.descriptor.sequence_length,
        )
        self._warmed_up = False

    def _sync_cuda(self) -> None:
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)

    def reset_context(self) -> None:
        self.preprocessor.reset()

    def warmup(self, iterations: int = 10) -> float:
        """Execute controlled warmup forward passes on zeros without mutating temporal context."""
        t0 = time.monotonic()
        dummy = torch.zeros(self.loaded.input_shape, dtype=torch.float32, device=self.device)
        with torch.inference_mode():
            for _ in range(max(1, int(iterations))):
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=self.use_amp):
                    out = self.model(dummy)
                if not torch.isfinite(out).all():
                    raise PilotSafetyError("Non-finite output during engine warmup.")
        self._sync_cuda()
        self._warmed_up = True
        return round((time.monotonic() - t0) * 1000.0, 3)

    def predict_frame(self, frame_rgb_uint8: np.ndarray, *, capture_ns: int) -> InferenceOutput:
        """Preprocess and run batch-size-1 inference on one RGB uint8 frame.

        Returns an `InferenceOutput` with `valid=False` and an explicit `invalid_reason` if
        causal context is not yet complete or if any safety/numerical check fails.
        """
        t_start_ns = time.monotonic_ns()
        try:
            t_pre0 = time.perf_counter_ns()
            pre = self.preprocessor.push_and_build(frame_rgb_uint8, capture_ns=capture_ns)
            t_pre1 = time.perf_counter_ns()
            preprocess_ms = (t_pre1 - t_pre0) / 1e6

            if pre is None:
                now_ns = time.monotonic_ns()
                return InferenceOutput(
                    command=None,
                    inference_start_ns=t_start_ns,
                    inference_end_ns=now_ns,
                    prediction_available_ns=now_ns,
                    preprocess_ms=preprocess_ms,
                    h2d_ms=0.0,
                    inference_ms=0.0,
                    postprocess_ms=0.0,
                    total_ms=preprocess_ms,
                    precision=self.precision,
                    device=str(self.device),
                    valid=False,
                    invalid_reason="insufficient_temporal_context",
                )

            t_h2d0 = time.perf_counter_ns()
            x = pre.tensor.to(self.device, dtype=torch.float32, non_blocking=False)
            self._sync_cuda()
            t_h2d1 = time.perf_counter_ns()
            h2d_ms = (t_h2d1 - t_h2d0) / 1e6

            t_inf0 = time.perf_counter_ns()
            with torch.inference_mode():
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=self.use_amp):
                    out = self.model(x)
            self._sync_cuda()
            t_inf1 = time.perf_counter_ns()
            t_end_ns = time.monotonic_ns()
            inference_ms = (t_inf1 - t_inf0) / 1e6

            t_post0 = time.perf_counter_ns()
            # Public `model(x)` ALREADY outputs physical commands — NEVER apply external throttle decode!
            arr = out.detach().cpu().float().numpy()
            cmd = PhysicalCommand.from_array(arr)
            t_post1 = time.perf_counter_ns()
            t_avail_ns = time.monotonic_ns()
            postprocess_ms = (t_post1 - t_post0) / 1e6
            total_ms = preprocess_ms + h2d_ms + inference_ms + postprocess_ms

            return InferenceOutput(
                command=cmd,
                inference_start_ns=t_start_ns,
                inference_end_ns=t_end_ns,
                prediction_available_ns=t_avail_ns,
                preprocess_ms=preprocess_ms,
                h2d_ms=h2d_ms,
                inference_ms=inference_ms,
                postprocess_ms=postprocess_ms,
                total_ms=total_ms,
                precision=self.precision,
                device=str(self.device),
                valid=True,
                invalid_reason=None,
            )
        except Exception as exc:
            now_ns = time.monotonic_ns()
            return InferenceOutput(
                command=None,
                inference_start_ns=t_start_ns,
                inference_end_ns=now_ns,
                prediction_available_ns=now_ns,
                preprocess_ms=0.0,
                h2d_ms=0.0,
                inference_ms=0.0,
                postprocess_ms=0.0,
                total_ms=(now_ns - t_start_ns) / 1e6,
                precision=self.precision,
                device=str(self.device),
                valid=False,
                invalid_reason=f"{type(exc).__name__}: {exc}",
            )

    def benchmark(self, frames_rgb_uint8: Sequence[np.ndarray], *, warmup_iters: int = 10) -> EngineBenchmarkSummary:
        """Run controlled batch-size-1 benchmark over provided RGB uint8 frames."""
        if not frames_rgb_uint8:
            raise ValueError("Benchmark requires at least one RGB frame.")
        self.reset_context()
        self.warmup(warmup_iters)
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)

        pre_l: list[float] = []
        h2d_l: list[float] = []
        inf_l: list[float] = []
        post_l: list[float] = []
        tot_l: list[float] = []

        t0 = time.monotonic()
        base_ns = 1_000_000_000
        for idx, frame in enumerate(frames_rgb_uint8):
            res = self.predict_frame(frame, capture_ns=base_ns + idx * 50_000_000)
            if res.valid:
                pre_l.append(res.preprocess_ms)
                h2d_l.append(res.h2d_ms)
                inf_l.append(res.inference_ms)
                post_l.append(res.postprocess_ms)
                tot_l.append(res.total_ms)
        elapsed_s = max(time.monotonic() - t0, 1e-6)
        vram_alloc = (
            round(torch.cuda.max_memory_allocated(self.device) / (1024**2), 2)
            if self.device.type == "cuda" and torch.cuda.is_available()
            else None
        )
        vram_res = (
            round(torch.cuda.max_memory_reserved(self.device) / (1024**2), 2)
            if self.device.type == "cuda" and torch.cuda.is_available()
            else None
        )
        return EngineBenchmarkSummary(
            checkpoint_id=self.loaded.descriptor.checkpoint_id,
            architecture=self.loaded.descriptor.architecture,
            device=str(self.device),
            precision=self.precision,
            iterations=len(tot_l),
            preprocess_ms=_percentiles(pre_l),
            h2d_ms=_percentiles(h2d_l),
            inference_ms=_percentiles(inf_l),
            postprocess_ms=_percentiles(post_l),
            total_ms=_percentiles(tot_l),
            effective_hz=len(tot_l) / elapsed_s,
            vram_allocated_mib=vram_alloc,
            vram_reserved_mib=vram_res,
        )


def compare_fp32_vs_fp16_equivalence(
    loaded: LoadedPilotModel,
    frames_rgb_uint8: Sequence[np.ndarray],
) -> dict[str, Any]:
    """Measure exact numerical difference between FP32 and FP16 AMP outputs on CUDA."""
    if loaded.device.type != "cuda":
        return {"available": False, "reason": "cuda_unavailable"}
    eng32 = RealTimeInferenceEngine(loaded, precision="fp32")
    eng16 = RealTimeInferenceEngine(loaded, precision="fp16_amp")
    eng32.warmup(5)
    eng16.warmup(5)

    p32: list[tuple[float, float, float, float]] = []
    p16: list[tuple[float, float, float, float]] = []
    base_ns = 1_000_000_000
    for i, fr in enumerate(frames_rgb_uint8):
        r32 = eng32.predict_frame(fr, capture_ns=base_ns + i * 50_000_000)
        r16 = eng16.predict_frame(fr, capture_ns=base_ns + i * 50_000_000)
        if r32.valid and r16.valid and r32.command is not None and r16.command is not None:
            p32.append(r32.command.as_tuple())
            p16.append(r16.command.as_tuple())
    if not p32:
        return {"available": False, "reason": "no_valid_pairs"}
    a32 = np.asarray(p32, dtype=np.float64)
    a16 = np.asarray(p16, dtype=np.float64)
    diff = np.abs(a32 - a16)
    return {
        "available": True,
        "n_samples": int(len(p32)),
        "max_abs_diff": float(np.max(diff)),
        "mean_abs_diff": float(np.mean(diff)),
        "per_axis_max_abs_diff": {
            ax: float(np.max(diff[:, idx]))
            for idx, ax in enumerate(("throttle", "yaw", "pitch", "roll"))
        },
    }
