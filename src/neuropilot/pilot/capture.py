"""Continuous X11 frame capture, deterministic replay source, and non-exclusive human controller reader (E06-I1 / E06-I2).

Safety invariant:
- Strictly observation-only. NEVER creates virtual devices or writes to `/dev/uinput`.
- Reuses FFmpeg `x11grab` continuous streaming with exact training bilinear scaling (`scale=W:H:flags=bilinear`)
  and bounded latest-frame queues (drop-oldest policy) so latency never accumulates.
- Reuses `PhysicalControllerRecorder` (`evdev`, non-exclusive, `CLOCK_MONOTONIC`) for human commands.
"""

from __future__ import annotations

from collections import deque
import logging
from pathlib import Path
import queue
import shutil
import signal
import subprocess
import threading
import time
from typing import Any, Callable, Protocol, Sequence
import zlib

import numpy as np

from neuropilot.pilot.contracts import CapturedFrame, HumanActionSample
from neuropilot.recorder.cli import DEFAULT_CONFIG, load_config
from neuropilot.recorder.config import ControllerConfig, WindowRegion
from neuropilot.recorder.controller import ActionRecord, PhysicalControllerRecorder
from neuropilot.recorder.window import WindowDiscoveryError, _TREE_RE, region_from_window_id

logger = logging.getLogger(__name__)

SIMULATOR_WINDOW_HINTS: tuple[str, ...] = (
    "fpv drone simulator",
    "fpvdrone",
    "fpv simulator",
)


def verify_simulator_in_region(
    region: WindowRegion,
    *,
    window_hints: Sequence[str] = SIMULATOR_WINDOW_HINTS,
    runner: Callable[[list[str]], str] | None = None,
) -> tuple[bool, str]:
    """Read-only X11 check verifying whether the FPV Drone Simulator window overlaps `region`.

    Never changes window focus and never uses AI vision.
    - Returns `(True, reason)` if the simulator window is confirmed visible inside `region`,
      or if X11 cannot definitively identify a simulator window title (inconclusive).
    - Returns `(False, clear_message)` ONLY when X11 confirms a matching simulator window
      exists but is outside `region` or not viewable.
    """
    display = region.display or ":0"

    def _default_run(cmd: list[str]) -> str:
        return subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=5).stdout

    run_fn = runner or _default_run
    try:
        tree = run_fn(["xwininfo", "-display", display, "-root", "-tree"])
    except (OSError, subprocess.SubprocessError):
        return True, "x11_check_unavailable"

    hints = tuple(h.casefold() for h in window_hints)
    matches: list[tuple[int, str]] = []
    for line in tree.splitlines():
        m = _TREE_RE.match(line)
        if not m:
            continue
        title = m.group(2)
        w, h = int(m.group(3)), int(m.group(4))
        if w < 200 or h < 200:
            continue
        title_cf = title.casefold()
        if any(hint in title_cf for hint in hints):
            matches.append((int(m.group(1), 16), title))

    if not matches:
        return True, "simulator_window_not_identified_by_title"

    rx1, ry1 = region.x, region.y
    rx2, ry2 = region.x + region.width, region.y + region.height
    best_outside_desc: str | None = None
    unviewable_title: str | None = None

    for wid, title in matches:
        try:
            wreg = region_from_window_id(wid, display=display, runner=run_fn, name=title)
        except WindowDiscoveryError:
            unviewable_title = title
            continue
        wx1, wy1 = wreg.x, wreg.y
        wx2, wy2 = wreg.x + wreg.width, wreg.y + wreg.height
        inter_w = max(0, min(rx2, wx2) - max(rx1, wx1))
        inter_h = max(0, min(ry2, wy2) - max(ry1, wy1))
        inter_area = inter_w * inter_h
        win_area = max(1, wreg.width * wreg.height)
        if (inter_area / win_area) >= 0.5:
            return True, f"simulator_window_verified:{title}"
        best_outside_desc = f"'{title}' em {wreg.width}x{wreg.height}+{wreg.x},{wreg.y}"

    if best_outside_desc is not None:
        return (
            False,
            f"Janela do FPV Drone Simulator ({best_outside_desc}) está fora da região selecionada "
            f"({region.width}x{region.height}+{region.x},{region.y}). "
            "Selecione o monitor correto ou posicione o simulador na região escolhida.",
        )
    if unviewable_title is not None:
        return (
            False,
            f"Janela do FPV Drone Simulator ('{unviewable_title}') não está visível (minimizada ou oculta). "
            "Coloque o simulador em primeiro plano antes de iniciar o Shadow Mode.",
        )
    return True, "inconclusive"


class CaptureError(RuntimeError):
    """Raised when continuous frame capture fails to initialize or stops abnormally."""


class FrameSource(Protocol):
    """Protocol implemented by live X11 capture and deterministic replay sources."""

    def start(self) -> None: ...
    def get_latest(self, timeout_s: float = 0.25) -> CapturedFrame | None: ...
    def stop(self) -> None: ...
    def status(self) -> dict[str, Any]: ...


def _read_exact(stream, n_bytes: int) -> bytes | None:
    """Read exactly `n_bytes` from a binary pipe; returns None on clean EOF."""
    chunks: list[bytes] = []
    remaining = n_bytes
    while remaining > 0:
        chunk = stream.read(remaining)
        if not chunk:
            return None
        chunks.append(chunk)
        remaining -= len(chunk)
    return chunks[0] if len(chunks) == 1 else b"".join(chunks)


def _has_nvenc() -> bool:
    """Best-effort check whether FFmpeg supports h264_nvenc."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        return False
    try:
        res = subprocess.run(
            [ffmpeg, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            timeout=4,
            check=False,
        )
        return "h264_nvenc" in res.stdout
    except (OSError, subprocess.SubprocessError):
        return False


def build_shadow_ffmpeg_command(
    region: WindowRegion,
    *,
    target_width: int,
    target_height: int,
    target_hz: int,
    video_output_path: Path | None = None,
    use_nvenc: bool = True,
) -> list[str]:
    """Build single-process continuous FFmpeg `x11grab` command.

    Outputs:
    - Always: `rawvideo` `rgb24` at `target_width x target_height` with `flags=bilinear`
      (matching `neuropilot.bc.snapshot` exact training preprocessing) on `pipe:1`.
    - Optionally (when `video_output_path` is provided): fragmented MP4 recording via
      `split=2` without spawning a second X11 grabber or per-frame subprocesses.
    """
    cmd: list[str] = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "warning",
        "-thread_queue_size",
        "512",
        "-f",
        "x11grab",
        "-draw_mouse",
        "0",
        "-framerate",
        str(int(target_hz)),
        "-video_size",
        f"{region.width}x{region.height}",
        "-i",
        f"{region.display}+{region.x},{region.y}",
        "-an",
    ]
    if video_output_path is not None:
        cmd.extend(
            [
                "-filter_complex",
                f"[0:v]split=2[rec][inf];[inf]scale={target_width}:{target_height}:flags=bilinear[outinf]",
                "-map",
                "[outinf]",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "pipe:1",
                "-map",
                "[rec]",
            ]
        )
        if use_nvenc:
            cmd.extend(
                [
                    "-c:v",
                    "h264_nvenc",
                    "-preset",
                    "p1",
                    "-tune",
                    "ll",
                    "-bf",
                    "0",
                    "-g",
                    str(int(target_hz)),
                    "-rc",
                    "vbr",
                    "-cq",
                    "23",
                    "-b:v",
                    "0",
                ]
            )
        else:
            cmd.extend(
                [
                    "-c:v",
                    "libx264",
                    "-preset",
                    "veryfast",
                    "-crf",
                    "23",
                    "-g",
                    str(int(target_hz)),
                ]
            )
        cmd.extend(
            [
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+frag_keyframe+empty_moov+default_base_moof",
                str(video_output_path),
            ]
        )
    else:
        cmd.extend(
            [
                "-vf",
                f"scale={target_width}:{target_height}:flags=bilinear",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "pipe:1",
            ]
        )
    return cmd


class X11ContinuousCapture:
    """Continuous X11 capture via a single FFmpeg process with bounded drop-oldest latest-frame queue."""

    def __init__(
        self,
        region: WindowRegion,
        *,
        target_width: int,
        target_height: int,
        target_hz: int = 20,
        queue_maxsize: int = 2,
        video_output_path: Path | None = None,
        log_path: Path | None = None,
        use_nvenc: bool | None = None,
    ) -> None:
        self.region = region
        self.target_width = int(target_width)
        self.target_height = int(target_height)
        self.target_hz = int(target_hz)
        self.queue_maxsize = max(1, int(queue_maxsize))
        self.video_output_path = video_output_path
        self.log_path = log_path
        self._use_nvenc = _has_nvenc() if use_nvenc is None else bool(use_nvenc)

        self._frame_bytes = self.target_width * self.target_height * 3
        self._queue: queue.Queue[CapturedFrame] = queue.Queue(maxsize=self.queue_maxsize)
        self._proc: subprocess.Popen | None = None
        self._reader_thread: threading.Thread | None = None
        self._stderr_thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()

        self._frames_captured = 0
        self._dropped_frames = 0
        self._repeated_frames = 0
        self._last_crc: int | None = None
        self._last_frame_ns: int | None = None
        self._error: str | None = None
        self._eof = False
        self._started = False
        self._command: list[str] = []

    def start(self) -> None:
        if self._started:
            return
        self._stop_event.clear()
        self._command = build_shadow_ffmpeg_command(
            self.region,
            target_width=self.target_width,
            target_height=self.target_height,
            target_hz=self.target_hz,
            video_output_path=self.video_output_path,
            use_nvenc=self._use_nvenc,
        )
        try:
            self._proc = subprocess.Popen(
                self._command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=self._frame_bytes * 2,
                start_new_session=True,
            )
        except OSError as exc:
            self._error = f"Failed to start FFmpeg x11grab: {exc}"
            raise CaptureError(self._error) from exc

        self._started = True
        self._stderr_thread = threading.Thread(
            target=self._drain_stderr, name="neuropilot-shadow-ffmpeg-stderr", daemon=True
        )
        self._reader_thread = threading.Thread(
            target=self._read_loop, name="neuropilot-shadow-capture", daemon=True
        )
        self._stderr_thread.start()
        self._reader_thread.start()

    def _drain_stderr(self) -> None:
        assert self._proc is not None and self._proc.stderr is not None
        log_fh = None
        try:
            if self.log_path is not None:
                self.log_path.parent.mkdir(parents=True, exist_ok=True)
                log_fh = self.log_path.open("a", encoding="utf-8")
            for raw_line in self._proc.stderr:
                text = raw_line.decode("utf-8", errors="replace")
                if log_fh is not None:
                    log_fh.write(text)
                    log_fh.flush()
        except Exception:
            pass
        finally:
            if log_fh is not None:
                try:
                    log_fh.close()
                except OSError:
                    pass

    def _read_loop(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        pending_drops = 0
        try:
            while True:
                buf = _read_exact(self._proc.stdout, self._frame_bytes)
                now_ns = time.monotonic_ns()
                if buf is None:
                    with self._lock:
                        self._eof = True
                        if not self._stop_event.is_set():
                            rc = self._proc.poll()
                            self._error = f"capture_eof (ffmpeg exit={rc})"
                    break

                # During graceful stop, keep draining stdout so FFmpeg flushes MP4 cleanly without pipe stall.
                if self._stop_event.is_set():
                    continue

                crc = zlib.crc32(buf)
                arr = np.frombuffer(buf, dtype=np.uint8).reshape(
                    self.target_height, self.target_width, 3
                ).copy()
                with self._lock:
                    fid = self._frames_captured
                    self._frames_captured += 1
                    repeated = self._last_crc is not None and crc == self._last_crc
                    if repeated:
                        self._repeated_frames += 1
                    self._last_crc = crc
                    self._last_frame_ns = now_ns

                frame = CapturedFrame(
                    frame_id=fid,
                    capture_ns=now_ns,
                    available_ns=time.monotonic_ns(),
                    rgb_uint8=arr,
                    width=self.target_width,
                    height=self.target_height,
                    dropped_before=pending_drops,
                    repeated=repeated,
                    valid=True,
                )
                pending_drops = 0

                # Bounded queue with explicit drop-oldest policy so latency never accumulates.
                while True:
                    try:
                        self._queue.put_nowait(frame)
                        break
                    except queue.Full:
                        try:
                            self._queue.get_nowait()
                            pending_drops += 1
                            with self._lock:
                                self._dropped_frames += 1
                        except queue.Empty:
                            pass
        except Exception as exc:
            with self._lock:
                self._error = f"capture_reader_error: {type(exc).__name__}: {exc}"
                self._eof = True

    def get_latest(self, timeout_s: float = 0.25) -> CapturedFrame | None:
        """Return the newest available frame, draining any older queued frames."""
        try:
            latest = self._queue.get(timeout=timeout_s)
        except queue.Empty:
            return None
        extra_dropped = 0
        while True:
            try:
                newer = self._queue.get_nowait()
                latest = newer
                extra_dropped += 1
            except queue.Empty:
                break
        if extra_dropped > 0:
            with self._lock:
                self._dropped_frames += extra_dropped
            return CapturedFrame(
                frame_id=latest.frame_id,
                capture_ns=latest.capture_ns,
                available_ns=latest.available_ns,
                rgb_uint8=latest.rgb_uint8,
                width=latest.width,
                height=latest.height,
                dropped_before=latest.dropped_before + extra_dropped,
                repeated=latest.repeated,
                valid=latest.valid,
                invalid_reason=latest.invalid_reason,
            )
        return latest

    def stop(self) -> None:
        self._stop_event.set()
        proc = self._proc
        if proc is not None:
            if proc.poll() is None:
                try:
                    if proc.stdin is not None:
                        proc.stdin.write(b"q")
                        proc.stdin.flush()
                except OSError:
                    pass
                for action, timeout in (
                    (lambda: None, 4.0),
                    (lambda: proc.send_signal(signal.SIGINT), 3.0),
                    (proc.terminate, 2.0),
                    (proc.kill, 2.0),
                ):
                    try:
                        action()
                    except OSError:
                        pass
                    try:
                        proc.wait(timeout=timeout)
                        break
                    except subprocess.TimeoutExpired:
                        continue
            for pipe in (proc.stdin, proc.stdout, proc.stderr):
                if pipe is not None:
                    try:
                        pipe.close()
                    except OSError:
                        pass
        for t in (self._reader_thread, self._stderr_thread):
            if t is not None and t.is_alive():
                t.join(timeout=3.0)
        self._started = False

    def status(self) -> dict[str, Any]:
        with self._lock:
            alive = self._proc is not None and self._proc.poll() is None
            return {
                "kind": "x11_continuous_ffmpeg",
                "running": alive and not self._stop_event.is_set(),
                "eof": self._eof,
                "error": self._error,
                "frames_captured": self._frames_captured,
                "dropped_frames": self._dropped_frames,
                "repeated_frames": self._repeated_frames,
                "queue_size": self._queue.qsize(),
                "queue_maxsize": self.queue_maxsize,
                "last_frame_ns": self._last_frame_ns,
                "region": {
                    "x": self.region.x,
                    "y": self.region.y,
                    "width": self.region.width,
                    "height": self.region.height,
                    "display": self.region.display,
                    "monitor_name": self.region.monitor_name,
                },
                "recording_video": self.video_output_path is not None,
                "encoder": "h264_nvenc" if self._use_nvenc else "libx264",
            }


class ReplayFrameSource:
    """Deterministic in-memory frame source for controlled Tests A, B, and E."""

    def __init__(
        self,
        frames_rgb_uint8: Sequence[np.ndarray],
        *,
        target_hz: float = 20.0,
        paced: bool = True,
        queue_maxsize: int = 2,
        stall_after_n: int | None = None,
        stale_offset_ns: int = 0,
        loop: bool = False,
    ) -> None:
        if not frames_rgb_uint8:
            raise ValueError("ReplayFrameSource requires at least one frame.")
        self._frames = [np.ascontiguousarray(f, dtype=np.uint8) for f in frames_rgb_uint8]
        self.target_hz = float(target_hz)
        self.paced = bool(paced)
        self.queue_maxsize = max(1, int(queue_maxsize))
        self.stall_after_n = stall_after_n
        self.stale_offset_ns = int(stale_offset_ns)
        self.loop = bool(loop)

        self._queue: queue.Queue[CapturedFrame] = queue.Queue(maxsize=self.queue_maxsize)
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._frames_captured = 0
        self._dropped_frames = 0
        self._repeated_frames = 0
        self._last_crc: int | None = None
        self._eof = False
        self._error: str | None = None

    def start(self) -> None:
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._produce, name="neuropilot-replay-source", daemon=True
        )
        self._thread.start()

    def _produce(self) -> None:
        period_s = 1.0 / max(self.target_hz, 1e-3)
        idx = 0
        pending_drops = 0
        t0 = time.monotonic()
        while not self._stop_event.is_set():
            if self.stall_after_n is not None and idx >= self.stall_after_n:
                with self._lock:
                    self._eof = True
                    self._error = "simulated_capture_loss"
                break
            if idx >= len(self._frames):
                if not self.loop:
                    with self._lock:
                        self._eof = True
                    break
            arr = self._frames[idx % len(self._frames)]
            if self.paced and idx > 0:
                target_t = t0 + idx * period_s
                wait_s = target_t - time.monotonic()
                if wait_s > 0:
                    if self._stop_event.wait(wait_s):
                        break

            now_ns = time.monotonic_ns()
            cap_ns = now_ns - self.stale_offset_ns
            crc = zlib.crc32(arr.tobytes())
            with self._lock:
                fid = self._frames_captured
                self._frames_captured += 1
                repeated = self._last_crc is not None and crc == self._last_crc
                if repeated:
                    self._repeated_frames += 1
                self._last_crc = crc

            frame = CapturedFrame(
                frame_id=fid,
                capture_ns=cap_ns,
                available_ns=now_ns,
                rgb_uint8=arr,
                width=int(arr.shape[1]),
                height=int(arr.shape[0]),
                dropped_before=pending_drops,
                repeated=repeated,
                valid=True,
            )
            pending_drops = 0
            while True:
                try:
                    self._queue.put_nowait(frame)
                    break
                except queue.Full:
                    try:
                        self._queue.get_nowait()
                        pending_drops += 1
                        with self._lock:
                            self._dropped_frames += 1
                    except queue.Empty:
                        pass
            idx += 1

    def get_latest(self, timeout_s: float = 0.25) -> CapturedFrame | None:
        try:
            latest = self._queue.get(timeout=timeout_s)
        except queue.Empty:
            return None
        extra_dropped = 0
        while True:
            try:
                latest = self._queue.get_nowait()
                extra_dropped += 1
            except queue.Empty:
                break
        if extra_dropped > 0:
            with self._lock:
                self._dropped_frames += extra_dropped
            return CapturedFrame(
                frame_id=latest.frame_id,
                capture_ns=latest.capture_ns,
                available_ns=latest.available_ns,
                rgb_uint8=latest.rgb_uint8,
                width=latest.width,
                height=latest.height,
                dropped_before=latest.dropped_before + extra_dropped,
                repeated=latest.repeated,
                valid=latest.valid,
                invalid_reason=latest.invalid_reason,
            )
        return latest

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "kind": "replay_in_memory",
                "running": self._thread is not None and self._thread.is_alive() and not self._stop_event.is_set(),
                "eof": self._eof,
                "error": self._error,
                "frames_captured": self._frames_captured,
                "dropped_frames": self._dropped_frames,
                "repeated_frames": self._repeated_frames,
                "queue_size": self._queue.qsize(),
                "queue_maxsize": self.queue_maxsize,
            }


class HumanControlReaderProtocol(Protocol):
    def start(self) -> None: ...
    def stop(self) -> None: ...
    def latest_action(self) -> HumanActionSample | None: ...
    def latest_causal_action(self, query_ns: int) -> HumanActionSample | None: ...
    def status(self) -> dict[str, Any]: ...


class HumanControlReader:
    """Non-exclusive human controller reader reusing `PhysicalControllerRecorder` (`CLOCK_MONOTONIC`)."""

    def __init__(
        self,
        *,
        session_id: str,
        controller_config_path: Path = DEFAULT_CONFIG,
        history_maxlen: int = 8192,
        on_sample: Callable[[HumanActionSample], None] | None = None,
    ) -> None:
        self.session_id = session_id
        self.controller_config_path = Path(controller_config_path)
        self._on_sample = on_sample
        self._history: deque[HumanActionSample] = deque(maxlen=max(64, int(history_maxlen)))
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._drain_thread: threading.Thread | None = None
        self._recorder: PhysicalControllerRecorder | None = None
        self._disconnected = False
        self._disconnect_reason: str | None = None
        self._disconnect_errno: int | None = None
        self._disconnect_ns: int | None = None
        self._last_valid_action_ns: int | None = None
        self._device_info: dict[str, Any] | None = None
        self._samples_seen = 0

    def start(self) -> None:
        cfg, _ = load_config(self.controller_config_path)
        ctrl_cfg = ControllerConfig(
            session_id=self.session_id,
            identity=cfg.controller.identity,
            calibration=cfg.controller.calibration,
            snapshot_hz=cfg.controller.snapshot_hz,
            queue_maxsize=cfg.controller.queue_maxsize,
        )
        self._recorder = PhysicalControllerRecorder(
            ctrl_cfg,
            on_disconnect=self._handle_disconnect,
        )
        discovered = self._recorder.start()
        self._device_info = discovered.to_metadata_dict()
        self._stop_event.clear()
        self._drain_thread = threading.Thread(
            target=self._drain_loop, name="neuropilot-shadow-controller", daemon=True
        )
        self._drain_thread.start()

    def _handle_disconnect(self, reason: str) -> None:
        if self._stop_event.is_set():
            return
        with self._lock:
            self._disconnected = True
            self._disconnect_reason = str(reason)
            if self._disconnect_ns is None:
                self._disconnect_ns = time.monotonic_ns()

    def _convert_record(self, rec: ActionRecord) -> HumanActionSample:
        return HumanActionSample(
            action_id=int(rec.action_id),
            timestamp_ns=int(rec.timestamp_ns),
            received_ns=int(rec.received_ns),
            throttle=None if rec.throttle is None else float(rec.throttle),
            yaw=None if rec.yaw is None else float(rec.yaw),
            pitch=None if rec.pitch is None else float(rec.pitch),
            roll=None if rec.roll is None else float(rec.roll),
            valid=bool(rec.state_valid),
            invalid_reason=rec.invalid_reason,
        )

    def _ingest_records(self, records: Sequence[ActionRecord]) -> None:
        for rec in records:
            sample = self._convert_record(rec)
            with self._lock:
                self._history.append(sample)
                self._samples_seen += 1
                if sample.valid and sample.throttle is not None:
                    self._last_valid_action_ns = sample.timestamp_ns
                if rec.record_subtype == "disconnect" and not self._stop_event.is_set():
                    self._disconnected = True
                    if self._disconnect_ns is None:
                        self._disconnect_ns = int(rec.timestamp_ns)
                    if rec.event_value is not None:
                        self._disconnect_errno = int(rec.event_value)
                    # Preserve original strerror/errno from _handle_disconnect; never overwrite with generic label.
                    if not self._disconnect_reason:
                        if rec.event_value is not None:
                            self._disconnect_reason = (
                                f"{rec.invalid_reason or 'controller_disconnected'} (errno={rec.event_value})"
                            )
                        else:
                            self._disconnect_reason = rec.invalid_reason or "controller_disconnected"
            if self._on_sample is not None:
                try:
                    self._on_sample(sample)
                except Exception:
                    pass

    def _drain_loop(self) -> None:
        assert self._recorder is not None
        while not self._stop_event.is_set():
            records = self._recorder.drain_records()
            if records:
                self._ingest_records(records)
            else:
                self._stop_event.wait(0.005)
        # Final drain after stop
        records = self._recorder.drain_records()
        if records:
            self._ingest_records(records)

    def latest_action(self) -> HumanActionSample | None:
        """Latest valid human action observed (operational instant). Returns None if disconnected."""
        with self._lock:
            if self._disconnected:
                return None
            for item in reversed(self._history):
                if item.valid and item.throttle is not None:
                    return item
            return None

    def latest_causal_action(self, query_ns: int) -> HumanActionSample | None:
        """Latest valid human action strictly satisfying `timestamp_ns <= query_ns` (causal).

        Never returns stale actions after a controller disconnect.
        """
        q = int(query_ns)
        with self._lock:
            if self._disconnected and (self._disconnect_ns is None or q >= self._disconnect_ns):
                return None
            for item in reversed(self._history):
                if item.timestamp_ns <= q and item.valid and item.throttle is not None:
                    return item
            return None

    def stop(self) -> None:
        self._stop_event.set()
        if self._recorder is not None:
            try:
                self._recorder.close()
            except Exception as exc:
                logger.warning("Error closing PhysicalControllerRecorder: %s", exc)
        if self._drain_thread is not None and self._drain_thread.is_alive():
            self._drain_thread.join(timeout=3.0)

    def status(self) -> dict[str, Any]:
        with self._lock:
            rec_stats = self._recorder.stats() if self._recorder is not None else None
            disconnected = self._disconnected or bool(rec_stats and rec_stats.get("disconnected"))
            reason = self._disconnect_reason or (rec_stats.get("disconnect_error") if rec_stats else None)
            now_ns = time.monotonic_ns()
            action_age_ms = (
                round(max(0.0, (now_ns - self._last_valid_action_ns) / 1e6), 2)
                if self._last_valid_action_ns is not None
                else None
            )
            return {
                "kind": "physical_evdev_non_exclusive",
                "connected": self._recorder is not None and not disconnected,
                "disconnected": disconnected,
                "disconnect_reason": reason,
                "disconnect_errno": self._disconnect_errno,
                "disconnect_ns": None if self._disconnect_ns is None else str(self._disconnect_ns),
                "last_valid_action_age_ms": action_age_ms,
                "device": self._device_info,
                "samples_seen": self._samples_seen,
                "history_size": len(self._history),
            }


class MockHumanControlReader:
    """Synthetic controllable human reader for Tests B and E (including disconnect & causal tests)."""

    def __init__(
        self,
        *,
        action_fn: Callable[[int], tuple[float, float, float, float]] | None = None,
        sample_hz: float = 120.0,
        disconnect_after_s: float | None = None,
        on_sample: Callable[[HumanActionSample], None] | None = None,
    ) -> None:
        self._action_fn = action_fn or (lambda _i: (0.55, 0.0, 0.0, 0.0))
        self.sample_hz = float(sample_hz)
        self.disconnect_after_s = disconnect_after_s
        self._on_sample = on_sample
        self._history: deque[HumanActionSample] = deque(maxlen=8192)
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._disconnected = False
        self._disconnect_reason: str | None = None
        self._next_id = 0

    def start(self) -> None:
        self._stop_event.clear()
        self._emit_once(time.monotonic_ns())
        self._thread = threading.Thread(
            target=self._loop, name="neuropilot-mock-controller", daemon=True
        )
        self._thread.start()

    def _emit_once(self, ts_ns: int) -> None:
        with self._lock:
            aid = self._next_id
            self._next_id += 1
        th, yw, pt, rl = self._action_fn(aid)
        sample = HumanActionSample(
            action_id=aid,
            timestamp_ns=ts_ns,
            received_ns=ts_ns,
            throttle=float(th),
            yaw=float(yw),
            pitch=float(pt),
            roll=float(rl),
            valid=True,
        )
        with self._lock:
            self._history.append(sample)
        if self._on_sample is not None:
            self._on_sample(sample)

    def push_sample(self, sample: HumanActionSample) -> None:
        """Manually inject a timestamped human sample (useful for exact causality unit tests)."""
        with self._lock:
            self._history.append(sample)
        if self._on_sample is not None:
            self._on_sample(sample)

    def simulate_disconnect(self, reason: str = "simulated_controller_disconnect", *, errno_val: int = 19) -> None:
        with self._lock:
            self._disconnected = True
            self._disconnect_reason = f"{reason} (errno={errno_val})" if "errno=" not in reason else reason
            self._disconnect_errno = errno_val
            if getattr(self, "_disconnect_ns", None) is None:
                self._disconnect_ns = time.monotonic_ns()

    def _loop(self) -> None:
        t0 = time.monotonic()
        period_s = 1.0 / max(self.sample_hz, 1.0)
        while not self._stop_event.wait(period_s):
            if self.disconnect_after_s is not None and (time.monotonic() - t0) >= self.disconnect_after_s:
                self.simulate_disconnect("simulated_controller_disconnect")
                break
            with self._lock:
                if self._disconnected:
                    break
            self._emit_once(time.monotonic_ns())

    def latest_action(self) -> HumanActionSample | None:
        with self._lock:
            if self._disconnected:
                return None
            for item in reversed(self._history):
                if item.valid and item.throttle is not None:
                    return item
            return None

    def latest_causal_action(self, query_ns: int) -> HumanActionSample | None:
        q = int(query_ns)
        with self._lock:
            disc_ns = getattr(self, "_disconnect_ns", None)
            if self._disconnected and (disc_ns is None or q >= disc_ns):
                return None
            for item in reversed(self._history):
                if item.timestamp_ns <= q and item.valid and item.throttle is not None:
                    return item
            return None

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "kind": "mock_human_controller",
                "connected": not self._disconnected,
                "disconnected": self._disconnected,
                "disconnect_reason": self._disconnect_reason,
                "samples_seen": self._next_id,
                "history_size": len(self._history),
            }
