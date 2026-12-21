"""Shadow Mode real-time orchestrator (E06-I2).

STRICT SAFETY INVARIANT:
- Shadow Mode is strictly observation and inference ONLY.
- NEVER sends predictions to the simulator, NEVER creates virtual controllers, NEVER touches `/dev/uinput`.
- Human pilot retains 100% control of the drone at all times.
"""

from __future__ import annotations

import base64
from collections import deque
from datetime import datetime, timezone
import io
from pathlib import Path
import signal
import threading
import time
from typing import Any, Callable

import numpy as np
from PIL import Image

from neuropilot.pilot.capture import (
    FrameSource,
    HumanControlReader,
    HumanControlReaderProtocol,
    X11ContinuousCapture,
    verify_simulator_in_region,
)
from neuropilot.pilot.config import REPO_ROOT, ShadowRuntimeConfig
from neuropilot.pilot.contracts import (
    NO_ACTUATION_POLICY,
    SHADOW_MODE_BANNER,
    HumanActionSample,
    PilotSafetyError,
)
from neuropilot.pilot.inference import RealTimeInferenceEngine
from neuropilot.pilot.model_loader import LoadedPilotModel, load_validated_model
from neuropilot.pilot.session import (
    BoundedSessionWriter,
    ShadowSessionLock,
    atomic_write_json,
    compute_shadow_quality_report,
    default_shadow_session_id,
    validate_shadow_session_id,
)
from neuropilot.pilot.telemetry import TelemetryTracker
from neuropilot.recorder.config import WindowRegion


def _encode_preview_jpeg(rgb_uint8: np.ndarray, *, max_width: int = 320) -> str:
    img = Image.fromarray(rgb_uint8, mode="RGB")
    if img.width > max_width:
        h = max(2, int(round(img.height * (max_width / img.width))))
        img = img.resize((max_width, h), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=72)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class ShadowModeRunner:
    """Runs one isolated Shadow Mode session with bounded queues, dual human/AI sync, and zero actuation."""

    def __init__(
        self,
        *,
        config: ShadowRuntimeConfig,
        checkpoint_id_or_path: str | Path | None = None,
        session_id: str | None = None,
        duration_s: float | None = None,
        countdown_s: float = 0.0,
        verify_simulator_window: bool = True,
        window_check_runner: Callable[[list[str]], str] | None = None,
        region: WindowRegion | None = None,
        frame_source: FrameSource | None = None,
        controller_reader: HumanControlReaderProtocol | None = None,
        loaded_model: LoadedPilotModel | None = None,
        sessions_root: Path | None = None,
        models_root: Path | None = None,
        experiments_root: Path | None = None,
        writer_hook: Callable[[str, list[dict[str, Any]]], None] | None = None,
        install_signal_handlers: bool = False,
        base_root: Path = REPO_ROOT,
    ) -> None:
        if config.mode != "shadow_only" or config.actuation_enabled is not False:
            raise PilotSafetyError(
                "ShadowModeRunner refuses to start unless mode='shadow_only' and actuation_enabled=False."
            )
        if frame_source is None and region is None:
            raise ValueError("ShadowModeRunner requires either a `region` (X11 capture) or an injected `frame_source`.")

        self.config = config
        self.base_root = Path(base_root).resolve()
        self.sessions_root = (
            Path(sessions_root).resolve()
            if sessions_root is not None
            else config.resolve_path(config.shadow_sessions_root, base_root=self.base_root)
        )
        self.models_root = (
            Path(models_root).resolve()
            if models_root is not None
            else config.resolve_path(config.models_root, base_root=self.base_root)
        )
        self.experiments_root = (
            Path(experiments_root).resolve()
            if experiments_root is not None
            else config.resolve_path(config.experiments_root, base_root=self.base_root)
        )
        self.checkpoint_spec = checkpoint_id_or_path or config.default_checkpoint_id
        self.session_id = validate_shadow_session_id(session_id or default_shadow_session_id())
        self.session_dir = self.sessions_root / self.session_id
        self.duration_s = None if duration_s is None else float(duration_s)
        self.countdown_s = max(0.0, float(countdown_s))
        self.verify_simulator_window = bool(verify_simulator_window)
        self._window_check_runner = window_check_runner
        self.region = region
        self._injected_frame_source = frame_source
        self._injected_controller = controller_reader
        self._injected_model = loaded_model
        self._writer_hook = writer_hook
        self._install_signal_handlers = bool(install_signal_handlers)

        self._stop_event = threading.Event()
        self._state_lock = threading.Lock()
        self._state = "idle"
        self._stop_reason = "not_started"
        self._failures: list[str] = []
        self._failure_counts: dict[str, int] = {}
        self._failure_events: list[dict[str, Any]] = []
        self._started_utc: str | None = None
        self._ended_utc: str | None = None
        self._started_monotonic_ns: int | None = None
        self._first_capture_ns: int | None = None
        self._countdown_deadline: float | None = None
        self._last_preview_t = 0.0
        self._preview_data_url: str | None = None

        self._latest_pred: dict[str, float] | None = None
        self._latest_human_causal: dict[str, float] | None = None
        self._latest_human_operational: dict[str, float] | None = None
        self._latest_diff: dict[str, float] | None = None
        self._latest_telemetry_row: dict[str, Any] | None = None
        self._recent_preds: deque[tuple[float, float, float, float]] = deque(maxlen=120)

        self._loaded: LoadedPilotModel | None = None
        self._engine: RealTimeInferenceEngine | None = None
        self._frame_source: FrameSource | None = None
        self._controller: HumanControlReaderProtocol | None = None
        self._writer: BoundedSessionWriter | None = None
        self._telemetry: TelemetryTracker | None = None
        self._lock = ShadowSessionLock(self.sessions_root)
        self._final_report: dict[str, Any] | None = None

    def request_stop(self, reason: str = "user_requested") -> None:
        with self._state_lock:
            if self._stop_reason in ("not_started", "running"):
                self._stop_reason = reason
        self._stop_event.set()

    def _record_failure(self, msg: str, *, code: str | None = None) -> bool:
        """Record a failure transition. Logs to shadow.log ONLY on first transition (never every 50 ms)."""
        key = code or msg
        now_ns = time.monotonic_ns()
        now_utc = datetime.now(timezone.utc).isoformat()
        is_new_transition = False
        with self._state_lock:
            prev = self._failure_counts.get(key, 0)
            self._failure_counts[key] = prev + 1
            if prev == 0:
                is_new_transition = True
                if msg not in self._failures:
                    self._failures.append(msg)
                self._failure_events.append(
                    {
                        "code": key,
                        "reason": msg,
                        "first_timestamp_ns": str(now_ns),
                        "first_timestamp_utc": now_utc,
                        "occurrences": 1,
                    }
                )
            else:
                for ev in self._failure_events:
                    if ev["code"] == key:
                        ev["occurrences"] = prev + 1
                        break
        if is_new_transition and self._writer is not None:
            self._writer.log(f"FAILURE [{key}]: {msg} (monotonic_ns={now_ns})")
        return is_new_transition

    def _compute_live_alerts(
        self,
        cap_status: dict[str, Any],
        ctrl_status: dict[str, Any],
        telem_row: dict[str, Any] | None,
    ) -> list[dict[str, str]]:
        alerts: list[dict[str, str]] = []
        if cap_status.get("error"):
            alerts.append({"level": "error", "code": "capture_error", "message": str(cap_status["error"])})
        if ctrl_status.get("disconnected"):
            alerts.append(
                {
                    "level": "error",
                    "code": "controller_disconnected",
                    "message": str(ctrl_status.get("disconnect_reason") or "Controle físico desconectado."),
                }
            )
        if telem_row is not None and telem_row.get("e2e_ms", 0.0) > 50.0:
            alerts.append(
                {
                    "level": "warning",
                    "code": "latency_gt_50ms",
                    "message": f"Latência E2E observável acima de 50 ms ({telem_row['e2e_ms']:.1f} ms).",
                }
            )
        if len(self._recent_preds) >= 20:
            arr = np.asarray(list(self._recent_preds), dtype=np.float64)
            thr = arr[:, 0]
            if float(np.min(thr)) > 0.05:
                alerts.append(
                    {
                        "level": "info",
                        "code": "no_throttle_reduction_le_005",
                        "message": f"Sem redução de throttle <= 0.05 nos últimos {len(arr)} frames (mín={np.min(thr):.3f}).",
                    }
                )
            if float(np.mean(thr >= 0.95)) > 0.30:
                alerts.append(
                    {
                        "level": "warning",
                        "code": "throttle_saturation",
                        "message": f"Saturação de throttle >= 0.95 em {100.0 * np.mean(thr >= 0.95):.0f}% da janela recente.",
                    }
                )
            if float(np.std(arr[:, 2])) < 0.025 and float(np.std(arr[:, 3])) < 0.025:
                alerts.append(
                    {
                        "level": "info",
                        "code": "pitch_roll_low_variance",
                        "message": "Baixa variância recente em pitch e roll (possível colapso de amplitude).",
                    }
                )
        return alerts

    def live_snapshot(self) -> dict[str, Any]:
        """Thread-safe snapshot for web monitoring UI (all int64 timestamps serialized as strings)."""
        with self._state_lock:
            state = self._state
            stop_reason = self._stop_reason
            failures = list(self._failures)
            started_utc = self._started_utc
            started_ns = self._started_monotonic_ns
            countdown_deadline = self._countdown_deadline
            preview = self._preview_data_url
            pred = dict(self._latest_pred) if self._latest_pred else None
            human_c = dict(self._latest_human_causal) if self._latest_human_causal else None
            human_o = dict(self._latest_human_operational) if self._latest_human_operational else None
            diff = dict(self._latest_diff) if self._latest_diff else None
            telem_row = dict(self._latest_telemetry_row) if self._latest_telemetry_row else None

        cap_status = self._frame_source.status() if self._frame_source is not None else {"running": False}
        ctrl_status = self._controller.status() if self._controller is not None else {"connected": False}
        writer_status = self._writer.status() if self._writer is not None else {}
        telem_summary = self._telemetry.summary() if self._telemetry is not None else {}
        elapsed_s = (
            round((time.monotonic_ns() - started_ns) / 1e9, 2)
            if started_ns is not None and state == "running"
            else telem_summary.get("elapsed_s", 0.0)
        )
        model_info = (
            {
                "loaded": True,
                "checkpoint_id": self._loaded.descriptor.checkpoint_id,
                "label": self._loaded.descriptor.label,
                "architecture": self._loaded.descriptor.architecture,
                "device": str(self._loaded.device),
                "precision": self.config.precision,
                "target_hz": self._loaded.descriptor.target_hz,
                "input_size": [self._loaded.descriptor.input_width, self._loaded.descriptor.input_height],
                "sequence_length": self._loaded.descriptor.sequence_length,
                "contract": self._loaded.contract,
            }
            if self._loaded is not None
            else {"loaded": False}
        )
        countdown_rem = (
            max(0, int(countdown_deadline - time.monotonic() + 0.999))
            if state == "countdown" and countdown_deadline is not None
            else 0
        )
        return {
            "active": state in ("preparing", "countdown", "starting", "running", "stopping"),
            "state": state,
            "mode": "shadow_only",
            "banner": SHADOW_MODE_BANNER,
            "actuation_policy": NO_ACTUATION_POLICY,
            "simulator_commands_sent": 0,
            "session_id": self.session_id,
            "started_at_utc": started_utc,
            "elapsed_s": elapsed_s,
            "duration_s": self.duration_s,
            "countdown_total_s": self.countdown_s,
            "countdown_remaining_s": countdown_rem,
            "stop_reason": stop_reason,
            "failures": failures,
            "ui_preview_hz": self.config.ui_preview_hz,
            "ui_preview_note": (
                f"Preview web limitado a {self.config.ui_preview_hz:g} Hz para preservar a inferência em {self.config.target_hz} Hz."
            ),
            "preview_image": preview,
            "model": model_info,
            "capture": cap_status,
            "controller": ctrl_status,
            "writer": writer_status,
            "commands": {
                "pred": pred,
                "human_causal": human_c,
                "human_operational": human_o,
                "diff_pred_minus_human": diff,
            },
            "telemetry_latest": telem_row,
            "telemetry_summary": telem_summary,
            "alerts": self._compute_live_alerts(cap_status, ctrl_status, telem_row),
        }

    def run(self) -> dict[str, Any]:
        """Execute Shadow Mode end-to-end synchronously until duration expires, stop requested, or error."""
        self._lock.acquire(self.session_id)
        prev_sigint = None
        prev_sigterm = None
        handlers_installed = False

        if self._install_signal_handlers and threading.current_thread() is threading.main_thread():
            def _sig_handler(signum, _frame):
                name = "sigint" if signum == signal.SIGINT else "sigterm"
                self.request_stop(f"signal_{name}")

            prev_sigint = signal.getsignal(signal.SIGINT)
            prev_sigterm = signal.getsignal(signal.SIGTERM)
            signal.signal(signal.SIGINT, _sig_handler)
            signal.signal(signal.SIGTERM, _sig_handler)
            handlers_installed = True

        owns_model = self._injected_model is None
        try:
            prep_start_ns = time.monotonic_ns()
            with self._state_lock:
                self._state = "preparing"
                self._stop_reason = "running"
                self._started_utc = datetime.now(timezone.utc).isoformat()
                self._started_monotonic_ns = prep_start_ns

            # 1. Load & warm up model BEFORE countdown and BEFORE creating any session files
            if self._injected_model is not None:
                self._loaded = self._injected_model
            else:
                self._loaded = load_validated_model(
                    self.checkpoint_spec,
                    device=self.config.device,
                    models_root=self.models_root,
                    experiments_root=self.experiments_root,
                )
            self._engine = RealTimeInferenceEngine(self._loaded, precision=self.config.precision)
            warmup_ms = self._engine.warmup(self.config.warmup_iterations)

            desc = self._loaded.descriptor
            effective_hz = int(desc.target_hz or self.config.target_hz)

            if self._stop_event.is_set():
                with self._state_lock:
                    self._state = "cancelled"
                    self._stop_reason = "cancelled_during_preparation"
                return {
                    "session_id": self.session_id,
                    "status": "cancelled",
                    "stop_reason": "cancelled_during_preparation",
                    "simulator_commands_sent": 0,
                }

            # 2. Optional cancellable countdown (zero recording, zero files written during countdown)
            countdown_dur_s = 0.0
            if self.countdown_s > 0.0:
                cd_start_ns = time.monotonic_ns()
                deadline = time.monotonic() + self.countdown_s
                with self._state_lock:
                    self._state = "countdown"
                    self._countdown_deadline = deadline
                while not self._stop_event.is_set():
                    rem = deadline - time.monotonic()
                    if rem <= 0.0:
                        break
                    self._stop_event.wait(min(0.05, rem))
                countdown_dur_s = max(0.0, (time.monotonic_ns() - cd_start_ns) / 1e9)
                with self._state_lock:
                    self._countdown_deadline = None
                if self._stop_event.is_set():
                    with self._state_lock:
                        self._state = "cancelled"
                        self._stop_reason = "cancelled_during_countdown"
                    return {
                        "session_id": self.session_id,
                        "status": "cancelled",
                        "stop_reason": "cancelled_during_countdown",
                        "simulator_commands_sent": 0,
                    }

            # 3. Read-only X11 simulator window check before starting live capture (never alters focus)
            if self._injected_frame_source is None and self.region is not None and self.verify_simulator_window:
                ok_win, win_msg = verify_simulator_in_region(
                    self.region, runner=self._window_check_runner
                )
                if not ok_win:
                    self._record_failure(win_msg, code="invalid_capture_region")
                    with self._state_lock:
                        self._state = "cancelled"
                        self._stop_reason = "invalid_capture_region"
                    return {
                        "session_id": self.session_id,
                        "status": "cancelled",
                        "stop_reason": "invalid_capture_region",
                        "failures": [win_msg],
                        "simulator_commands_sent": 0,
                    }

            startup_start_ns = time.monotonic_ns()
            preparation_dur_s = max(0.0, (startup_start_ns - prep_start_ns) / 1e9)
            with self._state_lock:
                self._state = "starting"

            # 4. Initialize bounded session writer (only AFTER countdown and region check succeed)
            self._writer = BoundedSessionWriter(
                self.session_dir,
                queue_maxsize=self.config.writer_queue_maxsize,
                write_hook=self._writer_hook,
            )
            self._writer.start()
            self._writer.log(
                f"Shadow Mode session starting: session_id={self.session_id}, "
                f"checkpoint={desc.checkpoint_id}, device={self._loaded.device}, "
                f"precision={self.config.precision}, warmup_ms={warmup_ms:.2f}, "
                f"preparation_s={preparation_dur_s:.2f}, countdown_s={countdown_dur_s:.2f}, actuation=DISABLED"
            )

            # 5. Initialize telemetry tracker with separated preparation/countdown/startup/active phases
            self._telemetry = TelemetryTracker(
                target_hz=float(effective_hz),
                device=str(self._loaded.device),
                session_start_ns=prep_start_ns,
                preparation_duration_s=preparation_dur_s,
                countdown_duration_s=countdown_dur_s,
                startup_start_ns=startup_start_ns,
            )

            # 4. Initialize non-exclusive human controller reader (NEVER creates virtual devices)
            def _on_human_sample(sample: HumanActionSample) -> None:
                if self._writer is not None:
                    self._writer.enqueue(
                        "human_actions",
                        {
                            "session_id": self.session_id,
                            "action_id": sample.action_id,
                            "timestamp_ns": sample.timestamp_ns,
                            "received_ns": sample.received_ns,
                            "throttle": sample.throttle,
                            "yaw": sample.yaw,
                            "pitch": sample.pitch,
                            "roll": sample.roll,
                            "valid": sample.valid,
                            "invalid_reason": sample.invalid_reason,
                        },
                    )

            if self._injected_controller is not None:
                self._controller = self._injected_controller
                if getattr(self._controller, "_on_sample", None) is None:
                    setattr(self._controller, "_on_sample", _on_human_sample)
            else:
                ctrl_cfg = self.config.resolve_path(self.config.controller_config_path, base_root=self.base_root)
                self._controller = HumanControlReader(
                    session_id=self.session_id,
                    controller_config_path=ctrl_cfg,
                    on_sample=_on_human_sample,
                )
            self._controller.start()

            # 5. Initialize continuous frame source
            if self._injected_frame_source is not None:
                self._frame_source = self._injected_frame_source
            else:
                assert self.region is not None
                video_out = (self.session_dir / "session.mp4") if self.config.record_video else None
                self._frame_source = X11ContinuousCapture(
                    self.region,
                    target_width=desc.input_width,
                    target_height=desc.input_height,
                    target_hz=effective_hz,
                    queue_maxsize=self.config.capture_queue_maxsize,
                    video_output_path=video_out,
                    log_path=self.session_dir / "ffmpeg.log",
                )
            self._frame_source.start()

            # 6. Write initial metadata.json
            metadata: dict[str, Any] = {
                "schema_version": "1.0",
                "mode": "shadow_only",
                "banner": SHADOW_MODE_BANNER,
                "actuation_policy": NO_ACTUATION_POLICY,
                "simulator_commands_sent": 0,
                "session_id": self.session_id,
                "status": "running",
                "started_at_utc": self._started_utc,
                "ended_at_utc": None,
                "started_monotonic_ns": str(self._started_monotonic_ns),
                "first_capture_ns": None,
                "duration_s": self.duration_s,
                "checkpoint_id": desc.checkpoint_id,
                "checkpoint_label": desc.label,
                "checkpoint_sha256": desc.checkpoint_sha256,
                "checkpoint_relpath": desc.checkpoint_relpath,
                "architecture": desc.architecture,
                "device": str(self._loaded.device),
                "precision": self.config.precision,
                "warmup_ms": warmup_ms,
                "target_hz": effective_hz,
                "input_width": desc.input_width,
                "input_height": desc.input_height,
                "sequence_length": desc.sequence_length,
                "normalization_policy": desc.normalization_policy,
                "inference_contract": self._loaded.contract,
                "ui_preview_hz": self.config.ui_preview_hz,
                "controller": self._controller.status(),
                "capture": self._frame_source.status(),
                "stop_reason": None,
            }
            atomic_write_json(self.session_dir / "metadata.json", metadata)

            with self._state_lock:
                self._state = "running"

            # 7. Real-time Shadow Mode observation loop
            # Programmed duration starts ONLY when active capture/inference begins (after first frame).
            pred_id = 0
            loop_t0: float | None = None
            preview_period_s = 1.0 / max(self.config.ui_preview_hz, 0.5)
            consecutive_empty = 0

            while not self._stop_event.is_set():
                if self.duration_s is not None and loop_t0 is not None and (time.monotonic() - loop_t0) >= self.duration_s:
                    self.request_stop("duration_completed")
                    break

                # Check persistence error
                w_stat = self._writer.status()
                if w_stat.get("error"):
                    self._record_failure(str(w_stat["error"]))
                    self.request_stop("persistence_error")
                    break

                frame = self._frame_source.get_latest(timeout_s=0.15)
                if frame is None:
                    cap_stat = self._frame_source.status()
                    if cap_stat.get("error"):
                        self._record_failure(str(cap_stat["error"]))
                        self.request_stop("capture_loss")
                        break
                    if cap_stat.get("eof"):
                        self.request_stop("source_eof")
                        break
                    consecutive_empty += 1
                    if consecutive_empty >= 30:  # ~4.5s without frames
                        self._record_failure("capture_timeout_no_frames")
                        self.request_stop("capture_timeout")
                        break
                    continue

                consecutive_empty = 0
                if self._first_capture_ns is None:
                    self._first_capture_ns = int(frame.capture_ns)
                    loop_t0 = time.monotonic()

                self._writer.enqueue(
                    "frames",
                    {
                        "session_id": self.session_id,
                        "frame_id": frame.frame_id,
                        "capture_timestamp_ns": frame.capture_ns,
                        "available_timestamp_ns": frame.available_ns,
                        "width": frame.width,
                        "height": frame.height,
                        "dropped_before": frame.dropped_before,
                        "repeated": frame.repeated,
                        "valid": frame.valid,
                        "invalid_reason": frame.invalid_reason,
                    },
                )

                # Check controller disconnect: record transition ONCE, invalidate human actions, and stop cleanly.
                ctrl_stat = self._controller.status()
                if ctrl_stat.get("disconnected"):
                    disc_reason = str(ctrl_stat.get("disconnect_reason") or "controller_disconnected")
                    self._record_failure(disc_reason, code="controller_disconnected")
                    self.request_stop("controller_disconnected")
                    break

                # Check staleness before inference
                pre_inf_ns = time.monotonic_ns()
                frame_age_ms = max(0.0, (pre_inf_ns - frame.capture_ns) / 1e6)
                is_stale = frame_age_ms > self.config.stale_frame_threshold_ms

                out = self._engine.predict_frame(frame.rgb_uint8, capture_ns=frame.capture_ns)

                # Dual human action association (strictly invalidated if controller disconnected):
                # (1) Causal at capture_timestamp_ns (strictly <= capture_timestamp_ns)
                # (2) Operational at prediction_available_ns
                ctrl_stat_post = self._controller.status()
                if ctrl_stat_post.get("disconnected"):
                    disc_reason = str(ctrl_stat_post.get("disconnect_reason") or "controller_disconnected")
                    self._record_failure(disc_reason, code="controller_disconnected")
                    human_causal = None
                    human_op = None
                else:
                    human_causal = self._controller.latest_causal_action(frame.capture_ns)
                    human_op = self._controller.latest_action()

                causality_violation = bool(
                    human_causal is not None and human_causal.timestamp_ns > frame.capture_ns
                )
                if causality_violation:
                    self._record_failure("causality_violation_detected", code="causality_violation")
                    human_causal = None

                causal_valid = bool(
                    human_causal is not None
                    and human_causal.valid
                    and human_causal.throttle is not None
                    and not ctrl_stat_post.get("disconnected")
                )
                op_valid = bool(
                    human_op is not None
                    and human_op.valid
                    and human_op.throttle is not None
                    and not ctrl_stat_post.get("disconnected")
                )

                invalid_reason: str | None = out.invalid_reason
                row_valid = bool(out.valid and out.command is not None)
                invalid_cmd = bool(not out.valid and out.invalid_reason != "insufficient_temporal_context")
                if is_stale:
                    row_valid = False
                    invalid_reason = (
                        f"stale_frame ({frame_age_ms:.1f} ms)"
                        if invalid_reason is None
                        else f"{invalid_reason}; stale_frame"
                    )
                if causality_violation:
                    row_valid = False
                    invalid_reason = "causality_violation"

                cmd = out.command
                e2e_ms = max(0.0, (out.prediction_available_ns - frame.capture_ns) / 1e6)

                pred_row = {
                    "session_id": self.session_id,
                    "prediction_id": pred_id,
                    "frame_id": frame.frame_id,
                    "capture_timestamp_ns": frame.capture_ns,
                    "frame_available_ns": frame.available_ns,
                    "inference_start_ns": out.inference_start_ns,
                    "inference_end_ns": out.inference_end_ns,
                    "prediction_available_ns": out.prediction_available_ns,
                    "checkpoint_id": desc.checkpoint_id,
                    "checkpoint_sha256": desc.checkpoint_sha256,
                    "pred_throttle": None if cmd is None else cmd.throttle,
                    "pred_yaw": None if cmd is None else cmd.yaw,
                    "pred_pitch": None if cmd is None else cmd.pitch,
                    "pred_roll": None if cmd is None else cmd.roll,
                    "human_causal_action_id": None if human_causal is None else human_causal.action_id,
                    "human_causal_timestamp_ns": None if human_causal is None else human_causal.timestamp_ns,
                    "human_causal_delta_ns": (
                        None if human_causal is None else (human_causal.timestamp_ns - frame.capture_ns)
                    ),
                    "human_causal_throttle": None if human_causal is None else human_causal.throttle,
                    "human_causal_yaw": None if human_causal is None else human_causal.yaw,
                    "human_causal_pitch": None if human_causal is None else human_causal.pitch,
                    "human_causal_roll": None if human_causal is None else human_causal.roll,
                    "human_operational_action_id": None if human_op is None else human_op.action_id,
                    "human_operational_timestamp_ns": None if human_op is None else human_op.timestamp_ns,
                    "human_operational_delta_ns": (
                        None if human_op is None else (human_op.timestamp_ns - out.prediction_available_ns)
                    ),
                    "human_operational_throttle": None if human_op is None else human_op.throttle,
                    "human_operational_yaw": None if human_op is None else human_op.yaw,
                    "human_operational_pitch": None if human_op is None else human_op.pitch,
                    "human_operational_roll": None if human_op is None else human_op.roll,
                    "preprocess_ms": out.preprocess_ms,
                    "h2d_ms": out.h2d_ms,
                    "inference_ms": out.inference_ms,
                    "postprocess_ms": out.postprocess_ms,
                    "latency_e2e_ms": e2e_ms,
                    "frame_age_ms": frame_age_ms,
                    "valid": row_valid,
                    "causal_valid": causal_valid,
                    "operational_valid": op_valid,
                    "invalid_reason": invalid_reason,
                }
                self._writer.enqueue("predictions", pred_row)
                pred_id += 1

                w_stat = self._writer.status()
                cap_stat = self._frame_source.status()
                telem = self._telemetry.record_step(
                    capture_ns=frame.capture_ns,
                    available_ns=frame.available_ns,
                    inference_start_ns=out.inference_start_ns,
                    prediction_available_ns=out.prediction_available_ns,
                    preprocess_ms=out.preprocess_ms,
                    h2d_ms=out.h2d_ms,
                    inference_ms=out.inference_ms,
                    postprocess_ms=out.postprocess_ms,
                    dropped_before=frame.dropped_before,
                    repeated=frame.repeated,
                    stale=is_stale,
                    valid=row_valid,
                    invalid_command=invalid_cmd,
                    causality_violation=causality_violation,
                    queue_depth=int(cap_stat.get("queue_size", 0)),
                    writer_overflow_count=int(w_stat.get("overflow_count", 0)),
                )
                telem_dict = {
                    "timestamp_ns": telem.timestamp_ns,
                    "capture_fps": telem.capture_fps,
                    "effective_inference_hz": telem.effective_inference_hz,
                    "capture_latency_ms": telem.capture_latency_ms,
                    "preprocess_ms": telem.preprocess_ms,
                    "h2d_ms": telem.h2d_ms,
                    "inference_ms": telem.inference_ms,
                    "postprocess_ms": telem.postprocess_ms,
                    "e2e_ms": telem.e2e_ms,
                    "frame_age_ms": telem.frame_age_ms,
                    "jitter_ms": telem.jitter_ms,
                    "dropped_frames": telem.dropped_frames,
                    "repeated_frames": telem.repeated_frames,
                    "stale_frames": telem.stale_frames,
                    "missed_deadlines": telem.missed_deadlines,
                    "invalid_commands": telem.invalid_commands,
                    "causality_violations": telem.causality_violations,
                    "cpu_percent": telem.cpu_percent,
                    "ram_rss_mib": telem.ram_rss_mib,
                    "gpu_util_percent": telem.gpu_util_percent,
                    "vram_allocated_mib": telem.vram_allocated_mib,
                    "vram_reserved_mib": telem.vram_reserved_mib,
                    "gpu_mem_used_mib": telem.gpu_mem_used_mib,
                }
                self._writer.enqueue("telemetry", telem_dict)

                # Update live monitor state (throttled JPEG preview to avoid slowing inference)
                now_mono = time.monotonic()
                new_preview = None
                if (now_mono - self._last_preview_t) >= preview_period_s:
                    self._last_preview_t = now_mono
                    try:
                        new_preview = _encode_preview_jpeg(frame.rgb_uint8)
                    except Exception:
                        new_preview = None

                pred_d = cmd.to_dict() if cmd is not None else None
                hc_d = (
                    {
                        "throttle": float(human_causal.throttle),
                        "yaw": float(human_causal.yaw),
                        "pitch": float(human_causal.pitch),
                        "roll": float(human_causal.roll),
                    }
                    if causal_valid and human_causal is not None
                    else None
                )
                ho_d = (
                    {
                        "throttle": float(human_op.throttle),
                        "yaw": float(human_op.yaw),
                        "pitch": float(human_op.pitch),
                        "roll": float(human_op.roll),
                    }
                    if op_valid and human_op is not None
                    else None
                )
                diff_d = (
                    {k: round(pred_d[k] - ho_d[k], 4) for k in ("throttle", "yaw", "pitch", "roll")}
                    if pred_d is not None and ho_d is not None
                    else None
                )
                with self._state_lock:
                    if new_preview is not None:
                        self._preview_data_url = new_preview
                    self._latest_pred = pred_d
                    self._latest_human_causal = hc_d
                    self._latest_human_operational = ho_d
                    self._latest_diff = diff_d
                    self._latest_telemetry_row = {
                        **telem_dict,
                        "timestamp_ns": str(telem.timestamp_ns),
                    }
                    if cmd is not None and row_valid:
                        self._recent_preds.append(cmd.as_tuple())

            # 8. Graceful shutdown & quality report generation
            self._telemetry.mark_active_end()
            with self._state_lock:
                self._state = "stopping"
                if self._stop_reason == "running":
                    self._stop_reason = "completed"

            self._frame_source.stop()
            self._controller.stop()
            writer_final = self._writer.close()
            if writer_final.get("error"):
                self._record_failure(str(writer_final["error"]), code="persistence_error")
            self._telemetry.mark_session_end()

            ended_utc = datetime.now(timezone.utc).isoformat()
            with self._state_lock:
                self._ended_utc = ended_utc
                stop_reason = self._stop_reason
                failures = list(self._failures)
                failure_events = [dict(ev) for ev in self._failure_events]

            has_fatal = bool(
                failures
                or stop_reason
                in ("controller_disconnected", "capture_loss", "capture_timeout", "persistence_error")
            )
            telem_final = self._telemetry.summary(has_fatal_failure=has_fatal)

            self._final_report = compute_shadow_quality_report(
                self.session_dir,
                session_id=self.session_id,
                checkpoint_id=desc.checkpoint_id,
                checkpoint_sha256=desc.checkpoint_sha256,
                target_hz=float(effective_hz),
                telemetry_summary=telem_final,
                writer_status=writer_final,
                stop_reason=stop_reason,
                failures=failures,
                failure_events=failure_events,
            )

            final_status = "compromised" if has_fatal else "completed"
            metadata["status"] = final_status
            metadata["technical_status"] = "compromised" if has_fatal else "ok"
            metadata["ended_at_utc"] = ended_utc
            metadata["first_capture_ns"] = None if self._first_capture_ns is None else str(self._first_capture_ns)
            metadata["stop_reason"] = stop_reason
            metadata["failures"] = failures
            metadata["failure_events"] = failure_events
            metadata["phase_durations_s"] = {
                "preparation_duration_s": telem_final.get("preparation_duration_s"),
                "countdown_duration_s": telem_final.get("countdown_duration_s"),
                "startup_duration_s": telem_final.get("startup_duration_s"),
                "active_inference_duration_s": telem_final.get("active_inference_duration_s"),
                "finalization_duration_s": telem_final.get("finalization_duration_s"),
                "total_session_duration_s": telem_final.get("total_session_duration_s"),
            }
            metadata["controller_final"] = self._controller.status()
            metadata["capture_final"] = self._frame_source.status()
            metadata["persistence_final"] = writer_final
            atomic_write_json(self.session_dir / "metadata.json", metadata)

            with self._state_lock:
                self._state = final_status
            return self._final_report

        except Exception as exc:
            self._record_failure(f"{type(exc).__name__}: {exc}")
            with self._state_lock:
                self._state = "failed"
                if self._stop_reason in ("not_started", "running"):
                    self._stop_reason = f"exception:{type(exc).__name__}"
            raise
        finally:
            if self._frame_source is not None:
                try:
                    self._frame_source.stop()
                except Exception:
                    pass
            if self._controller is not None:
                try:
                    self._controller.stop()
                except Exception:
                    pass
            if self._writer is not None:
                try:
                    self._writer.close()
                except Exception:
                    pass
            if owns_model and self._loaded is not None:
                try:
                    self._loaded.unload()
                except Exception:
                    pass
            if handlers_installed:
                signal.signal(signal.SIGINT, prev_sigint)
                signal.signal(signal.SIGTERM, prev_sigterm)
            self._lock.release()
