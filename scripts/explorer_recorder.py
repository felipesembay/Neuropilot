"""Vincula o recorder ao processo do Explorer no Linux, inclusive em queda abrupta."""
import ctypes
import os
from pathlib import Path
import signal
import sys


class ErrorTee:
    """Mantém o stderr no terminal e copia as mensagens "Erro: " para o Explorer."""

    def __init__(self, stream, fd):
        self.stream, self.fd = stream, fd

    def write(self, text):
        if text.startswith("Erro: "):
            os.write(self.fd, text[6:].encode())
        return self.stream.write(text)

    def __getattr__(self, name):
        return getattr(self.stream, name)


def cancelled(*_):
    # Cancelamento antes de o recorder instalar os próprios handlers: nada foi gravado.
    os.write(1, "Cancelado antes de iniciar; nada foi gravado.\n".encode())
    os._exit(5)


if __name__ == "__main__":
    signal.signal(signal.SIGINT, cancelled)
    parent = int(sys.argv[1])
    # Conferir também a morte do pai anterior ao prctl (PR_SET_PDEATHSIG).
    if ctypes.CDLL(None).prctl(1, signal.SIGINT, 0, 0, 0) or os.getppid() != parent:
        sys.exit(1)
    fd = os.environ.pop("NEUROPILOT_ERROR_FD", None)
    if fd:
        sys.stderr = ErrorTee(sys.stderr, int(fd))
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    try:
        from neuropilot.recorder.cli import main
        sys.exit(main(["record", *sys.argv[2:]]))
    except Exception as exc:
        print(f"Erro: {type(exc).__name__}: {exc}", file=sys.stderr)
        raise
