"""Uma gravação por raiz. A captura, sincronização e validação pertencem à CLI."""
import base64
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import subprocess
import sys
import time

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field, StrictInt

from neuropilot.recorder.cli import DEFAULT_CONFIG, EXIT_BY_STATE, load_config
from neuropilot.recorder.config import WindowRegion
from neuropilot.recorder.controller import ControllerError, discover_physical_controller
from neuropilot.recorder.session import default_session_id
from neuropilot.recorder.video import build_ffmpeg_command
from neuropilot.recorder.window import resolve_region

from .catalog import SESSION_ID, _read
from .management import TERMINAL, conflict, locked

PROJECT = Path(__file__).resolve().parents[3]
CLI = [sys.executable, "-B", str(PROJECT / "scripts/record_session.py")]
ACTIVE = ("recording", "processing", "validating")


class Stop(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    job: str = Field(pattern="^[0-9a-f]{32}$")


class Start(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    name: str = Field(pattern=f"^{SESSION_ID.pattern}$")
    monitor: str = Field(min_length=1, max_length=180)
    duration: StrictInt | None = Field(gt=0, le=86400)
    countdown: StrictInt = Field(default=5, ge=0, le=300)


def monitors():
    output = subprocess.run(["xrandr", "--query"], timeout=5, capture_output=True,
                            text=True, check=True).stdout
    display = os.environ.get("DISPLAY") or ":0"
    result = {}
    for line in output.splitlines():
        match = re.match(r"^(\S+) connected (?:primary )?(\d+)x(\d+)\+(\d+)\+(\d+)\b", line)
        if match:
            name, w, h, x, y = match.groups()
            region = WindowRegion(int(x), int(y), int(w), int(h), display, monitor_name=name)
            result[f"{name}:{w}x{h}+{x}+{y}"] = region
    return result


def thumbnail(video, region):
    command = build_ffmpeg_command(video, region, Path("unused"))
    inputs = command[:command.index("-i") + 2]
    proc = subprocess.run([*inputs, "-frames:v", "1", "-vf", "scale=320:-2",
                           "-f", "image2pipe", "-vcodec", "mjpeg", "pipe:1"],
                          stdin=subprocess.DEVNULL, capture_output=True, timeout=6, check=True)
    return "data:image/jpeg;base64," + base64.b64encode(proc.stdout).decode()


def options(root):
    config, _ = load_config(DEFAULT_CONFIG)
    try:
        found = discover_physical_controller(config.controller.identity)
        device = f"{found.name} · {found.path}"
    except (ControllerError, OSError):
        device = None
    screens = []
    for key, region in monitors().items():
        try:
            image = thumbnail(config.video, region)
        except (OSError, subprocess.SubprocessError):
            image = None
        screens.append(dict(id=key, name=region.monitor_name, width=region.width, height=region.height,
                            x=region.x, y=region.y, image=image))
    return dict(monitors=screens, controller=device, name=default_session_id(),
                video=config.video.to_metadata_dict(), snapshot_hz=config.controller.snapshot_hz,
                free=shutil.disk_usage(root if root.exists() else root.parent).free,
                rate=config.storage.estimated_mb_per_min, minimum=config.storage.min_free_start_gib,
                stop=config.storage.min_free_stop_gib)


def preflight(request, root):
    region = monitors().get(request.monitor)
    if not region or region.width % 2 or region.height % 2:
        conflict("Monitor indisponível ou dimensões incompatíveis. Reabra a seleção.")
    resolve_region(explicit=region, display=region.display)
    target = ["--region", f"{region.x},{region.y},{region.width},{region.height}",
              "--output-dir", str(root)]
    check = subprocess.run([*CLI, "check", *target], cwd=PROJECT, capture_output=True,
                           text=True, timeout=25, stdin=subprocess.DEVNULL)
    if check.returncode:
        failures = [s for s in check.stdout.splitlines() if s.startswith("[FALHA]")]
        raise HTTPException(409, " • ".join(failures) or "Falha na verificação do recorder.")
    return target


class Recorder:
    def __init__(self, storage):
        self.storage = storage
        self.root = storage.root
        self.process = None
        self.job = None
        self.result = None
        self.name = None
        self.stopping = False
        self.end = None
        self.started = 0
        self.deadline = 0
        self.request = None
        self.errors = None

    def active_name(self):
        if self.process and self.process.poll() is None:
            return self.name
        return None

    def start(self, request, target):
        # Executar no thread principal do Uvicorn, dono do sinal de morte do pai.
        with locked(self.root):
            self.storage.check_roots()
            if self.active_name():
                conflict("Já existe uma gravação em andamento.")
            if any(os.path.lexists(base / request.name) for base in (self.root, self.storage.trash)):
                conflict("Nome já usado no catálogo ou na lixeira.")
            self._launch(request, target)
            self.name = request.name
            self.request = request
            self.job = secrets.token_hex(16)
            self.result = None
            self.deadline = time.monotonic() + request.countdown
            self.started = self.deadline
            self.stopping = False
            self.end = None

    def _launch(self, request, target):
        args = [sys.executable, "-B", str(PROJECT / "scripts/explorer_recorder.py"),
                str(os.getpid()), *target, "--name", request.name, "--countdown", str(request.countdown)]
        if self.errors is not None:
            os.close(self.errors)
        # A trava de exclusividade é adquirida somente pelo recorder.
        self.errors = os.memfd_create("recorder-errors")
        fds = [self.errors]
        try:
            if request.duration is None:
                config = json.loads(DEFAULT_CONFIG.read_text())
                config["duration_s"] = None
                fd = os.memfd_create("recorder-manual")
                fds.append(fd)
                os.write(fd, json.dumps(config).encode())
                args.extend(["--config", f"/proc/self/fd/{fd}"])
            else:
                args.extend(["--duration", str(request.duration)])
            self.process = subprocess.Popen(args, cwd=PROJECT, pass_fds=fds, start_new_session=True,
                                            stdin=subprocess.DEVNULL,
                                            env={**os.environ, "NEUROPILOT_ERROR_FD": str(self.errors)})
        finally:
            for fd in fds[1:]:
                os.close(fd)

    def _published(self):
        path = self.root / self.name
        if path.is_symlink() or self.root.resolve() != self.root:
            return {}, {}
        def read(file):
            return _read(file) if not file.is_symlink() and file.is_file() else {}
        return read(path / "metadata.json"), read(path / "quality_report.json")

    def stop(self, normal=True):
        """SIGUSR1 só durante a captura; antes dela (ou ao fechar o servidor) é SIGINT."""
        if self.active_name() and not self.stopping:
            state = self._published()[0].get("session_status")
            if state in ("processing", "validating", *TERMINAL):
                return
            self.process.send_signal(signal.SIGUSR1 if normal and state == "recording" else signal.SIGINT)
            self.stopping = True

    def _size(self):
        try:
            return sum(entry.stat(follow_symlinks=False).st_size
                       for entry in os.scandir(self.root / self.name) if entry.is_file(follow_symlinks=False))
        except OSError:
            return None

    def status(self):
        if self.result is not None:
            return self.result
        if not self.process:
            return {"active": False, "state": "idle"}
        code = self.process.poll()
        meta, report = self._published()
        now = time.monotonic()
        state = meta.get("session_status")
        if state in ("processing", "validating", *TERMINAL) or code is not None:
            if self.end is None:
                self.end = now
        if code is not None:
            if state not in TERMINAL or code != EXIT_BY_STATE.get(state):
                state = "cancelled" if not meta and (code == 5 or self.stopping) else "failed"
        elif state not in ACTIVE and state not in TERMINAL:
            state = "countdown" if now < self.deadline else "starting"
        reasons = report.get("rejection_reasons") or meta.get("rejection_reasons") or []
        # Mensagem do próprio recorder (stderr), também quando a sessão nem chegou a existir.
        error = os.pread(self.errors, 2000, 0).decode(errors="replace").strip() if code else ""
        if error:
            reasons = [error, *reasons]
        if state == "failed" and not reasons:
            reasons = [f"Recorder encerrado (código {code}). Consulte o terminal."]
        data = dict(active=code is None, job=self.job, name=self.name, state=state, stopping=self.stopping,
                    remaining=max(0, int(self.deadline - now + 0.999)),
                    elapsed=report.get("duration_s") or max(0, int((self.end or now) - self.started)),
                    free=shutil.disk_usage(self.root).free, technical=report.get("technical_status"),
                    reasons=reasons, duration=self.request.duration,
                    monitor=self.request.monitor.split(":")[0], fps=load_config(DEFAULT_CONFIG)[0].video.target_fps,
                    size=self._size())
        if code is not None:
            self.result = data
        return data
