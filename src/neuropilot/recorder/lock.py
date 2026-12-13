"""Trava única de gravação (flock). O kernel a libera quando o processo termina."""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
import os
from pathlib import Path

LOCK_ENV = "NEUROPILOT_RECORDER_LOCK"  # usado pelos testes para não disputar a trava real
_DEFAULT = Path(__file__).resolve().parents[3] / "data" / ".recorder.lock"


class RecorderBusy(RuntimeError):
    """Outro processo está gravando."""


def _open() -> int:
    path = Path(os.environ.get(LOCK_ENV) or _DEFAULT)
    path.parent.mkdir(parents=True, exist_ok=True)
    return os.open(path, os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600)


def _busy_message(fd: int) -> str:
    owner = os.pread(fd, 200, 0).decode(errors="replace")
    return f"Já existe uma gravação em andamento ({owner or 'sessão desconhecida'})."


def busy() -> str | None:
    """Mensagem se houver gravação ativa; não retém a trava."""
    fd = _open()
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
    except BlockingIOError:
        return _busy_message(fd)
    finally:
        os.close(fd)
    return None


@contextmanager
def recorder_lock(session_id: str):
    fd = _open()
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RecorderBusy(_busy_message(fd)) from None
        os.ftruncate(fd, 0)
        os.pwrite(fd, session_id.encode(), 0)
        yield
    finally:
        os.close(fd)
