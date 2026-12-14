"""Captura X11/NVENC (perfil do I1), amostragem de relógio e correspondência de frames (I4-B)."""

from __future__ import annotations

from dataclasses import dataclass
import io
from itertools import zip_longest
import json
from pathlib import Path
import re
import signal
import subprocess
import tempfile
import threading
from typing import Callable, Iterator

from neuropilot.recorder.config import SessionPaths, VideoConfig, WindowRegion
from neuropilot.recorder.contracts import ClockSampleSink
from neuropilot.recorder.sync import ClockPairSample, RawVideoFrame, sample_clock_pair, ticks_to_ns

_SHOWINFO_FRAME = re.compile(
    r"\[Parsed_showinfo_\d+[^\]]*\]\s+n:\s*(\d+)\s+pts:\s*(-?\d+)\s+pts_time:.*?checksum:([0-9A-Fa-f]+)"
)
_SHOWINFO_TB = re.compile(r"\[Parsed_showinfo_\d+[^\]]*\]\s+config in time_base:\s*(\d+)/(\d+)")
_SHOWINFO_FRAME_HINT = re.compile(r"\[Parsed_showinfo_\d+[^\]]*\]\s+n:")


class VideoCaptureError(RuntimeError):
    """Falha ao iniciar, encerrar ou verificar a captura de vídeo."""


class FrameCorrespondenceError(VideoCaptureError):
    """showinfo e arquivo de vídeo não correspondem frame a frame."""


def build_ffmpeg_command(config: VideoConfig, region: WindowRegion, output: Path) -> list[str]:
    """Comando validado no I1 (docs/data_recorder_validation.md, seção 8)."""
    movflags = (
        ["-movflags", "+frag_keyframe+empty_moov+default_base_moof"] if config.fragmented_mp4 else []
    )
    return [
        "ffmpeg", "-y", "-hide_banner",
        "-thread_queue_size", str(config.thread_queue_size),
        "-f", "x11grab", "-draw_mouse", str(int(config.draw_mouse)),
        "-framerate", str(config.target_fps),
        "-video_size", f"{region.width}x{region.height}",
        "-i", f"{region.display}+{region.x},{region.y}",
        "-an", "-copyts",
        "-vf", "showinfo,setpts=PTS-STARTPTS",
        "-c:v", config.encoder, "-preset", config.preset, "-tune", config.tune,
        "-bf", str(config.bframes), "-g", str(config.gop_size),
        "-rc", config.rate_control, "-cq", str(config.cq), "-b:v", "0",
        "-pix_fmt", config.pix_fmt, "-fps_mode", config.fps_mode,
        "-enc_time_base", config.enc_time_base,
        "-video_track_timescale", str(config.video_track_timescale),
        *movflags,
        str(output),
    ]


@dataclass(frozen=True)
class VideoResult:
    returncode: int | None
    stop_method: str  # q, sigint, sigterm, sigkill ou already_exited
    frames_logged: int
    parse_errors: int
    failure: str | None

    @property
    def ok(self) -> bool:
        """Somente encerramento pedido por `q`, sem falhas e com frames registrados."""
        return (
            self.stop_method == "q"
            and self.returncode == 0
            and self.failure is None
            and self.parse_errors == 0
            and self.frames_logged > 0
        )


class VideoCapture:
    """Executa o FFmpeg, drena stderr continuamente e persiste cada registro showinfo."""

    def __init__(
        self,
        command: list[str],
        *,
        showinfo_path: Path,
        log_path: Path,
        output_path: Path,
        stop_timeouts_s: tuple[float, float, float, float] = (10.0, 5.0, 3.0, 3.0),
    ) -> None:
        self.command = command
        self.showinfo_path = showinfo_path
        self.log_path = log_path
        self.output_path = output_path
        self._timeouts = stop_timeouts_s
        self._process: subprocess.Popen | None = None
        self._reader: threading.Thread | None = None
        self._frames = 0
        self._parse_errors = 0
        self._failure: str | None = None
        self._time_base: tuple[int, int] | None = None
        self._progress = threading.Condition()
        self._result: VideoResult | None = None

    def start(self) -> None:
        if self._process is not None:
            raise VideoCaptureError("Captura já iniciada.")
        for path in (self.output_path, self.showinfo_path):
            if path.exists():
                raise VideoCaptureError(f"Não sobrescrevo gravação existente: {path}")
        showinfo = self.showinfo_path.open("x", encoding="utf-8")
        log = self.log_path.open("a", encoding="utf-8")
        try:
            # Sessão própria: Ctrl+C no terminal não atinge o FFmpeg; quem encerra é stop().
            self._process = subprocess.Popen(
                self.command,
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                start_new_session=True,
            )
        except OSError as exc:
            showinfo.close()
            log.close()
            raise VideoCaptureError(f"Não foi possível iniciar o FFmpeg: {exc}") from exc
        self._reader = threading.Thread(
            target=self._drain, args=(showinfo, log), name="neuropilot-ffmpeg-stderr", daemon=True
        )
        self._reader.start()

    def _drain(self, showinfo, log) -> None:
        stream = io.TextIOWrapper(self._process.stderr, encoding="utf-8", errors="replace")
        try:
            for line in stream:
                # Após uma falha, continua drenando para não bloquear o FFmpeg.
                if self._failure is None:
                    try:
                        self._handle_line(line, showinfo, log)
                    except Exception as exc:  # registrada e reprovada em VideoResult
                        self._failure = f"{type(exc).__name__}: {exc}"
        except Exception as exc:
            self._failure = self._failure or f"{type(exc).__name__}: {exc}"
        finally:
            for handle in (stream, showinfo, log):
                try:
                    handle.close()
                except OSError as exc:
                    self._failure = self._failure or f"{type(exc).__name__}: {exc}"

    def _handle_line(self, line: str, showinfo, log) -> None:
        frame = _SHOWINFO_FRAME.search(line)
        if frame:
            if self._time_base is None or int(frame.group(1)) != self._frames + self._parse_errors:
                self._parse_errors += 1
                return
            showinfo.write(
                json.dumps(
                    {
                        "n": int(frame.group(1)),
                        "pts": int(frame.group(2)),
                        "time_base_num": self._time_base[0],
                        "time_base_den": self._time_base[1],
                        "checksum": frame.group(3),
                    }
                )
                + "\n"
            )
            showinfo.flush()
            with self._progress:
                self._frames += 1
                self._progress.notify_all()
            return
        if _SHOWINFO_FRAME_HINT.search(line):
            self._parse_errors += 1
        time_base = _SHOWINFO_TB.search(line)
        if time_base:
            self._time_base = (int(time_base.group(1)), int(time_base.group(2)))
        if not line.startswith("frame="):
            log.write(line)

    def wait_for_frames(self, count: int, timeout: float) -> bool:
        with self._progress:
            return self._progress.wait_for(lambda: self._frames >= count, timeout)

    @property
    def frames_logged(self) -> int:
        return self._frames

    @property
    def running(self) -> bool:
        return self._process is not None and self._process.poll() is None

    def stop(self) -> VideoResult:
        """Encerra por `q`, escalando para SIGINT, SIGTERM e SIGKILL (sem garantia após SIGKILL)."""
        if self._result is not None:
            return self._result
        process = self._process
        if process is None:
            raise VideoCaptureError("Captura não iniciada.")
        method = "already_exited"
        if process.poll() is None:
            steps = (
                ("q", self._send_quit),
                ("sigint", lambda: process.send_signal(signal.SIGINT)),
                ("sigterm", process.terminate),
                ("sigkill", process.kill),
            )
            for (method, action), timeout in zip(steps, self._timeouts):
                action()
                try:
                    process.wait(timeout)
                    break
                except subprocess.TimeoutExpired:
                    continue
        try:
            process.stdin.close()
        except OSError:
            pass
        self._reader.join(10)
        if self._reader.is_alive():
            self._failure = self._failure or "leitor de stderr não encerrou"
        self._result = VideoResult(
            process.poll(), method, self._frames, self._parse_errors, self._failure
        )
        return self._result

    def _send_quit(self) -> None:
        try:
            self._process.stdin.write(b"q")
            self._process.stdin.flush()
        except OSError:
            pass  # processo já saindo; a espera e a escalada tratam o restante


class ClockSampler:
    """Amostra REALTIME/MONOTONIC no início, periodicamente e no encerramento."""

    def __init__(
        self,
        sink: ClockSampleSink,
        *,
        sample_hz: float = 1.0,
        sample_fn: Callable[[], ClockPairSample] = sample_clock_pair,
    ) -> None:
        if not sample_hz >= 1.0:
            raise ValueError("sample_hz deve ser >= 1.0 Hz.")
        self._sink = sink
        self._interval_s = 1.0 / sample_hz
        self._sample_fn = sample_fn
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.samples_written = 0
        self.failure: str | None = None

    def _sample(self) -> None:
        self._sink.write(self._sample_fn())
        self.samples_written += 1

    def start(self) -> None:
        if self._thread is not None:
            raise RuntimeError("ClockSampler já iniciado.")
        self._sample()  # antes da captura; falha aqui impede o início
        self._thread = threading.Thread(target=self._loop, name="neuropilot-clock", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        try:
            while not self._stop.wait(self._interval_s):
                self._sample()
        except BaseException as exc:  # nenhuma thread produtora morre em silêncio
            self.failure = f"{type(exc).__name__}: {exc}"

    def stop(self) -> bool:
        """Grava a amostra final e fecha o destino. False indica série incompleta."""
        if self._thread is None or self._stop.is_set():
            return self.failure is None and self._thread is not None
        self._stop.set()
        self._thread.join(5)
        if self._thread.is_alive():
            self.failure = self.failure or "amostrador de relógio não encerrou"
            return False
        for action in (self._sample, self._sink.close):
            try:
                action()
            except Exception as exc:
                self.failure = self.failure or f"{type(exc).__name__}: {exc}"
        return self.failure is None


def _probe(path: Path, entries: str) -> Iterator[str]:
    """Saída do ffprobe linha a linha; qualquer erro reportado reprova o arquivo."""
    # -threads 0: ffprobe decodifica em uma única thread por padrão; a saída é idêntica.
    command = [
        "ffprobe", "-v", "error", "-threads", "0", "-select_streams", "v:0",
        "-show_entries", entries, "-of", "csv=p=0", str(path),
    ]
    with tempfile.TemporaryFile(mode="w+") as errors:
        # Sessão própria: um segundo Ctrl+C durante o processamento não derruba o ffprobe.
        with subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=errors, text=True, start_new_session=True
        ) as process:
            try:
                for line in process.stdout:
                    if line.strip():
                        yield line.strip().split(",")[0]
            except GeneratorExit:
                process.kill()
                raise
        if process.returncode < 0:  # morto por sinal: falha de execução, não conteúdo corrompido
            raise RuntimeError(f"ffprobe interrompido pelo sinal {-process.returncode}")
        errors.seek(0)
        message = errors.read(2000).strip()
        if process.returncode != 0 or message:
            raise FrameCorrespondenceError(f"ffprobe reprovou {path.name}: {message}")


def video_time_base(path: Path) -> tuple[int, int]:
    values = list(_probe(path, "stream=time_base"))
    if len(values) != 1:
        raise FrameCorrespondenceError(f"Time base indisponível em {path.name}: {values}")
    num, den = values[0].split("/")
    return int(num), int(den)


class VideoFrameSource:
    """FrameSource: pareia showinfo[i] com o PTS real do frame i do arquivo, em streaming.

    Contagem igual e PTS relativos dentro da tolerância são necessários, mas não provam
    identidade visual. Divergência lança FrameCorrespondenceError; como pode ocorrer só
    no último frame, o consumidor deve descartar a saída parcial (escrita atômica).
    """

    def __init__(self, session_id: str, *, tolerance_us: int = 10) -> None:
        if type(tolerance_us) is not int or tolerance_us < 0:
            raise ValueError("tolerance_us deve ser inteiro não negativo.")
        self.session_id = session_id
        self.tolerance_ns = tolerance_us * 1_000
        self.frames_matched = 0
        self.max_pts_error_ns: int | None = None

    def iter_raw_frames(self, paths: SessionPaths) -> Iterator[RawVideoFrame]:
        self.frames_matched, self.max_pts_error_ns = 0, None
        num, den = video_time_base(paths.video)
        first: tuple[int, int] | None = None
        with paths.showinfo_raw.open(encoding="utf-8") as showinfo:
            for line, pts_text in zip_longest(showinfo, _probe(paths.video, "frame=pts")):
                index = self.frames_matched
                if line is None or pts_text is None:
                    side = "showinfo" if line is None else "vídeo"
                    raise FrameCorrespondenceError(
                        f"Contagens diferentes: {side} terminou após {index} frames."
                    )
                try:
                    info = json.loads(line)
                    pts_raw = int(pts_text)
                    source_raw = info["pts"]
                    tb = (info["time_base_num"], info["time_base_den"])
                    if info["n"] != index or type(source_raw) is not int:
                        raise ValueError("índice ou PTS inválido")
                except (ValueError, KeyError, TypeError) as exc:
                    raise FrameCorrespondenceError(f"Registro inválido no frame {index}: {exc}") from exc
                source_ns, pts_ns = ticks_to_ns(source_raw, *tb), ticks_to_ns(pts_raw, num, den)
                first = first or (source_ns, pts_ns)
                error = abs((source_ns - first[0]) - (pts_ns - first[1]))
                if error > self.tolerance_ns:
                    raise FrameCorrespondenceError(
                        f"Frame {index}: PTS relativo diverge {error} ns (limite {self.tolerance_ns})."
                    )
                self.max_pts_error_ns = max(error, self.max_pts_error_ns or 0)
                self.frames_matched += 1
                yield RawVideoFrame(
                    session_id=self.session_id,
                    frame_id=index,
                    source_pts_raw=source_raw,
                    source_time_base_num=tb[0],
                    source_time_base_den=tb[1],
                    source_clock="CLOCK_REALTIME",
                    pts_raw=pts_raw,
                    pts_time_base_num=num,
                    pts_time_base_den=den,
                    raw_checksum=info.get("checksum"),
                )
        if not self.frames_matched:
            raise FrameCorrespondenceError("Nenhum frame para corresponder.")
