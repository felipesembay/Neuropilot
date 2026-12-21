"""Computational, temporal, and hardware resource telemetry for E06-I1 / E06-I2.

Explicit scientific distinction:
- All latencies measured here represent software-observable pipeline timings on `CLOCK_MONOTONIC`
  (capture availability -> preprocessing -> H2D -> inference -> postprocessing -> prediction available).
- Physical simulator render-to-display latency is NOT measured by software telemetry and is flagged
  explicitly in every report.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
import resource
import shutil
import subprocess
import threading
import time
from typing import Any, Sequence

import numpy as np
import torch

from neuropilot.pilot.contracts import INITIAL_ENGINEERING_TARGETS


@dataclass(frozen=True)
class TelemetryRow:
    timestamp_ns: int
    capture_fps: float
    effective_inference_hz: float
    capture_latency_ms: float
    preprocess_ms: float
    h2d_ms: float
    inference_ms: float
    postprocess_ms: float
    e2e_ms: float
    frame_age_ms: float
    jitter_ms: float
    dropped_frames: int
    repeated_frames: int
    stale_frames: int
    missed_deadlines: int
    invalid_commands: int
    causality_violations: int
    cpu_percent: float | None
    ram_rss_mib: float | None
    gpu_util_percent: float | None
    vram_allocated_mib: float | None
    vram_reserved_mib: float | None
    gpu_mem_used_mib: float | None


def _percentiles(values: Sequence[float]) -> dict[str, float | None]:
    if not values:
        return {"count": 0, "mean": None, "p50": None, "p95": None, "p99": None, "max": None}
    arr = np.asarray(values, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean": round(float(np.mean(arr)), 4),
        "p50": round(float(np.percentile(arr, 50)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
        "p99": round(float(np.percentile(arr, 99)), 4),
        "max": round(float(np.max(arr)), 4),
    }


def _read_process_rss_mib() -> float | None:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    kb = int(line.split()[1])
                    return round(kb / 1024.0, 2)
    except OSError:
        pass
    try:
        # ru_maxrss is in KiB on Linux
        return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
    except Exception:
        return None


def _query_nvidia_smi() -> tuple[float | None, float | None]:
    """Return (gpu_util_percent, gpu_mem_used_mib) via nvidia-smi, or (None, None)."""
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None, None
    try:
        res = subprocess.run(
            [
                exe,
                "--query-gpu=utilization.gpu,memory.used",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=1.5,
            check=False,
        )
        if res.returncode != 0 or not res.stdout.strip():
            return None, None
        first_line = res.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        if len(parts) < 2:
            return None, None
        return float(parts[0]), float(parts[1])
    except (OSError, subprocess.SubprocessError, ValueError):
        return None, None


class TelemetryTracker:
    """Thread-safe monotonic timing, deadline, queue, and resource telemetry tracker."""

    def __init__(
        self,
        *,
        target_hz: float = 20.0,
        device: str = "cpu",
        nvidia_poll_interval_s: float = 2.0,
        session_start_ns: int | None = None,
        preparation_duration_s: float = 0.0,
        countdown_duration_s: float = 0.0,
        startup_start_ns: int | None = None,
    ) -> None:
        self.target_hz = float(target_hz)
        self.nominal_period_ms = 1000.0 / max(self.target_hz, 1e-3)
        self.device = str(device)
        self._nvidia_poll_interval_s = float(nvidia_poll_interval_s)

        self._lock = threading.Lock()
        self._session_start_ns = int(session_start_ns) if session_start_ns is not None else time.monotonic_ns()
        self._startup_start_ns = int(startup_start_ns) if startup_start_ns is not None else self._session_start_ns
        self._preparation_duration_s = max(0.0, float(preparation_duration_s))
        self._countdown_duration_s = max(0.0, float(countdown_duration_s))
        self._active_start_ns: int | None = None
        self._active_end_ns: int | None = None
        self._session_end_ns: int | None = None
        self._last_pred_ns: int | None = None
        self._last_cpu_wall = time.monotonic()
        self._last_cpu_proc = time.process_time()
        self._cpu_cores = max(1, os.cpu_count() or 1)

        self._last_nvidia_poll = 0.0
        self._cached_gpu_util: float | None = None
        self._cached_gpu_mem_mib: float | None = None

        self._capture_lat_ms: list[float] = []
        self._preprocess_ms: list[float] = []
        self._h2d_ms: list[float] = []
        self._inference_ms: list[float] = []
        self._postprocess_ms: list[float] = []
        self._e2e_ms: list[float] = []
        self._frame_age_ms: list[float] = []
        self._jitter_ms: list[float] = []
        self._ram_samples_mib: list[float] = []

        self._frames_seen = 0
        self._inferences_total = 0
        self._inferences_valid = 0
        self._dropped_frames = 0
        self._repeated_frames = 0
        self._stale_frames = 0
        self._missed_deadlines = 0
        self._invalid_commands = 0
        self._causality_violations = 0
        self._queue_depth_max = 0
        self._writer_overflow_count = 0
        self._simulator_commands_sent = 0  # Structural invariant: ALWAYS 0 in Shadow Mode

    def _sample_resources_unlocked(self) -> tuple[float | None, float | None, float | None, float | None, float | None, float | None]:
        now_wall = time.monotonic()
        now_proc = time.process_time()
        dt_wall = now_wall - self._last_cpu_wall
        cpu_pct: float | None = None
        if dt_wall >= 0.1:
            cpu_pct = round(100.0 * max(0.0, now_proc - self._last_cpu_proc) / (dt_wall * self._cpu_cores), 2)
            self._last_cpu_wall = now_wall
            self._last_cpu_proc = now_proc

        ram_mib = _read_process_rss_mib()
        if ram_mib is not None:
            self._ram_samples_mib.append(ram_mib)

        vram_alloc: float | None = None
        vram_res: float | None = None
        if self.device.startswith("cuda") and torch.cuda.is_available():
            vram_alloc = round(torch.cuda.memory_allocated() / (1024**2), 2)
            vram_res = round(torch.cuda.memory_reserved() / (1024**2), 2)
            if (now_wall - self._last_nvidia_poll) >= self._nvidia_poll_interval_s:
                self._cached_gpu_util, self._cached_gpu_mem_mib = _query_nvidia_smi()
                self._last_nvidia_poll = now_wall

        return (
            cpu_pct,
            ram_mib,
            self._cached_gpu_util,
            vram_alloc,
            vram_res,
            self._cached_gpu_mem_mib,
        )

    def mark_active_end(self, end_ns: int | None = None) -> None:
        with self._lock:
            if self._active_end_ns is None or end_ns is not None:
                self._active_end_ns = int(end_ns) if end_ns is not None else time.monotonic_ns()

    def mark_session_end(self, end_ns: int | None = None) -> None:
        with self._lock:
            self._session_end_ns = int(end_ns) if end_ns is not None else time.monotonic_ns()

    def record_step(
        self,
        *,
        capture_ns: int,
        available_ns: int,
        inference_start_ns: int,
        prediction_available_ns: int,
        preprocess_ms: float,
        h2d_ms: float,
        inference_ms: float,
        postprocess_ms: float,
        dropped_before: int,
        repeated: bool,
        stale: bool,
        valid: bool,
        invalid_command: bool,
        causality_violation: bool,
        queue_depth: int = 0,
        writer_overflow_count: int = 0,
    ) -> TelemetryRow:
        """Record one inference cycle and return a structured TelemetryRow."""
        capture_latency_ms = max(0.0, (available_ns - capture_ns) / 1e6)
        frame_age_ms = max(0.0, (inference_start_ns - capture_ns) / 1e6)
        e2e_ms = max(0.0, (prediction_available_ns - capture_ns) / 1e6)

        with self._lock:
            if self._active_start_ns is None:
                self._active_start_ns = int(capture_ns)
            self._active_end_ns = int(prediction_available_ns)
            self._frames_seen += 1
            self._inferences_total += 1
            if valid:
                self._inferences_valid += 1
            self._dropped_frames += max(0, int(dropped_before))
            if repeated:
                self._repeated_frames += 1
            if stale:
                self._stale_frames += 1
            if invalid_command:
                self._invalid_commands += 1
            if causality_violation:
                self._causality_violations += 1
            if queue_depth > self._queue_depth_max:
                self._queue_depth_max = int(queue_depth)
            self._writer_overflow_count = max(self._writer_overflow_count, int(writer_overflow_count))

            if e2e_ms > self.nominal_period_ms:
                self._missed_deadlines += 1

            jitter_ms = 0.0
            if self._last_pred_ns is not None:
                dt_ms = (prediction_available_ns - self._last_pred_ns) / 1e6
                jitter_ms = abs(dt_ms - self.nominal_period_ms)
                self._jitter_ms.append(jitter_ms)
            self._last_pred_ns = prediction_available_ns

            self._capture_lat_ms.append(capture_latency_ms)
            self._preprocess_ms.append(float(preprocess_ms))
            self._h2d_ms.append(float(h2d_ms))
            self._inference_ms.append(float(inference_ms))
            self._postprocess_ms.append(float(postprocess_ms))
            self._e2e_ms.append(e2e_ms)
            self._frame_age_ms.append(frame_age_ms)

            active_elapsed_s = max((prediction_available_ns - self._active_start_ns) / 1e9, 1e-6)
            cap_fps = (self._frames_seen + self._dropped_frames) / active_elapsed_s
            eff_hz = self._inferences_valid / active_elapsed_s

            cpu_pct, ram_mib, gpu_util, vram_alloc, vram_res, gpu_mem = self._sample_resources_unlocked()

            return TelemetryRow(
                timestamp_ns=prediction_available_ns,
                capture_fps=round(cap_fps, 2),
                effective_inference_hz=round(eff_hz, 2),
                capture_latency_ms=round(capture_latency_ms, 4),
                preprocess_ms=round(float(preprocess_ms), 4),
                h2d_ms=round(float(h2d_ms), 4),
                inference_ms=round(float(inference_ms), 4),
                postprocess_ms=round(float(postprocess_ms), 4),
                e2e_ms=round(e2e_ms, 4),
                frame_age_ms=round(frame_age_ms, 4),
                jitter_ms=round(jitter_ms, 4),
                dropped_frames=self._dropped_frames,
                repeated_frames=self._repeated_frames,
                stale_frames=self._stale_frames,
                missed_deadlines=self._missed_deadlines,
                invalid_commands=self._invalid_commands,
                causality_violations=self._causality_violations,
                cpu_percent=cpu_pct,
                ram_rss_mib=ram_mib,
                gpu_util_percent=gpu_util,
                vram_allocated_mib=vram_alloc,
                vram_reserved_mib=vram_res,
                gpu_mem_used_mib=gpu_mem,
            )

    def summary(self, *, has_fatal_failure: bool = False) -> dict[str, Any]:
        with self._lock:
            now_ns = time.monotonic_ns()
            session_end_ns = self._session_end_ns if self._session_end_ns is not None else now_ns
            total_duration_s = max((session_end_ns - self._session_start_ns) / 1e9, 0.0)

            if self._active_start_ns is not None:
                active_end_ns = self._active_end_ns if self._active_end_ns is not None else now_ns
                startup_duration_s = max((self._active_start_ns - self._startup_start_ns) / 1e9, 0.0)
                active_duration_s = max((active_end_ns - self._active_start_ns) / 1e9, 1e-6)
                finalization_duration_s = (
                    max((session_end_ns - active_end_ns) / 1e9, 0.0)
                    if self._session_end_ns is not None
                    else 0.0
                )
                cap_fps = (self._frames_seen + self._dropped_frames) / active_duration_s
                eff_hz = self._inferences_valid / active_duration_s
            else:
                startup_duration_s = max((session_end_ns - self._startup_start_ns) / 1e9, 0.0)
                active_duration_s = 0.0
                finalization_duration_s = 0.0
                cap_fps = 0.0
                eff_hz = 0.0

            e2e_stats = _percentiles(self._e2e_ms)
            e2e_p95 = e2e_stats["p95"]

            ram_growth_mib = (
                round(self._ram_samples_mib[-1] - self._ram_samples_mib[0], 2)
                if len(self._ram_samples_mib) >= 2
                else 0.0
            )
            vram_peak_mib = (
                round(torch.cuda.max_memory_allocated() / (1024**2), 2)
                if self.device.startswith("cuda") and torch.cuda.is_available()
                else None
            )

            targets_check = {
                "nominal_hz": self.target_hz,
                "effective_hz_met": (not has_fatal_failure) and (eff_hz >= INITIAL_ENGINEERING_TARGETS["min_effective_hz"]),
                "e2e_p95_met": (
                    (not has_fatal_failure)
                    and e2e_p95 is not None
                    and e2e_p95 <= INITIAL_ENGINEERING_TARGETS["max_e2e_p95_ms"]
                ),
                "zero_causality_violations": self._causality_violations == 0,
                "zero_invalid_commands": self._invalid_commands == 0,
                "zero_unbounded_queue_growth": self._writer_overflow_count == 0,
                "zero_simulator_commands_sent": self._simulator_commands_sent == 0,
                "session_uncompromised": not has_fatal_failure,
            }

            return {
                "elapsed_s": round(active_duration_s, 3),
                "preparation_duration_s": round(self._preparation_duration_s, 3),
                "countdown_duration_s": round(self._countdown_duration_s, 3),
                "startup_duration_s": round(startup_duration_s, 3),
                "active_inference_duration_s": round(active_duration_s, 3),
                "finalization_duration_s": round(finalization_duration_s, 3),
                "total_session_duration_s": round(total_duration_s, 3),
                "target_hz": self.target_hz,
                "nominal_period_ms": round(self.nominal_period_ms, 3),
                "capture_fps": round(cap_fps, 2),
                "effective_inference_hz": round(eff_hz, 2),
                "frames_seen": self._frames_seen,
                "inferences_total": self._inferences_total,
                "inferences_valid": self._inferences_valid,
                "dropped_frames": self._dropped_frames,
                "repeated_frames": self._repeated_frames,
                "stale_frames": self._stale_frames,
                "missed_deadlines": self._missed_deadlines,
                "invalid_commands": self._invalid_commands,
                "causality_violations": self._causality_violations,
                "queue_depth_max": self._queue_depth_max,
                "writer_overflow_count": self._writer_overflow_count,
                "simulator_commands_sent": self._simulator_commands_sent,
                "latencies_ms": {
                    "capture": _percentiles(self._capture_lat_ms),
                    "preprocess": _percentiles(self._preprocess_ms),
                    "h2d": _percentiles(self._h2d_ms),
                    "inference": _percentiles(self._inference_ms),
                    "postprocess": _percentiles(self._postprocess_ms),
                    "e2e_observable": e2e_stats,
                    "frame_age": _percentiles(self._frame_age_ms),
                    "jitter": _percentiles(self._jitter_ms),
                },
                "resources": {
                    "ram_rss_start_mib": self._ram_samples_mib[0] if self._ram_samples_mib else None,
                    "ram_rss_end_mib": self._ram_samples_mib[-1] if self._ram_samples_mib else None,
                    "ram_rss_growth_mib": ram_growth_mib,
                    "gpu_util_percent_last": self._cached_gpu_util,
                    "gpu_mem_used_mib_last": self._cached_gpu_mem_mib,
                    "vram_peak_allocated_mib": vram_peak_mib,
                },
                "engineering_targets": INITIAL_ENGINEERING_TARGETS,
                "engineering_targets_evaluation": targets_check,
                "latency_measurement_note": (
                    "Latências reportadas medem apenas o pipeline observável em software (CLOCK_MONOTONIC). "
                    "A latência física de renderização/exibição do simulador FPV não é mensurada por este software."
                ),
            }
