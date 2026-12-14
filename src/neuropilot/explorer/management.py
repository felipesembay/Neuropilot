"""Operações locais serializadas. As sessões nunca são copiadas ou editadas."""
from contextlib import contextmanager
import ctypes
import fcntl
import hashlib
import hmac
import json
import os
from pathlib import Path
import secrets
import shutil
import stat
import time
from typing import Literal

from fastapi import HTTPException
from pydantic import BaseModel, ConfigDict, Field

from neuropilot.recorder import session_guard as guard

from .catalog import SESSION_ID, _read, _rows, FRAMES_SCHEMA

TERMINAL = {"completed", "failed", "interrupted", "rejected"}


class Action(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    name: str = Field(pattern=f"^{SESSION_ID.pattern}$")
    action: Literal["discard", "restore", "purge"]


class Confirmation(Action):
    token: str = Field(pattern="^[0-9a-f]{64}$")


def conflict(message):
    raise HTTPException(409, message)


def directory(path: Path):
    if path.is_symlink() or path.resolve() != path:
        conflict("Diretório inseguro.")
    path.mkdir(mode=0o700, exist_ok=True)


@contextmanager
def locked(root: Path):
    directory(root)
    fd = os.open(root, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def move(source, target, name):
    # Linux RENAME_NOREPLACE também protege contra uma criação concorrente pela CLI.
    raw = os.fsencode(name)
    if ctypes.CDLL(None, use_errno=True).renameat2(source, raw, target, raw, 1):
        error = ctypes.get_errno()
        raise OSError(error, os.strerror(error))


def audit(fd, operation, result):
    entry = dict(operation, timestamp_ns=str(time.time_ns()), result=result)
    line = (json.dumps(entry) + "\n").encode()
    if os.write(fd, line) != len(line):
        raise OSError("auditoria incompleta")
    os.fsync(fd)


class Management:
    def __init__(self, root):
        self.root = root
        self.home = root.parent / f".{root.name}-explorer"
        self.trash = self.home / "trash"
        self.secret = secrets.token_bytes()

    def check_roots(self):
        for path in (self.root, self.home, self.trash):
            if path.is_symlink() or path.resolve() != path:
                conflict("Diretório inseguro.")

    def preview(self, request):
        self.check_roots()
        name = request.name
        source = self.root if request.action == "discard" else self.trash
        path = source / name
        if not SESSION_ID.fullmatch(name) or path.is_symlink() or not path.is_dir():
            conflict("Sessão indisponível.")
        info = path.stat()
        digest = hmac.new(self.secret, digestmod=hashlib.sha256)
        digest.update(str((request.action, name, info.st_ino, info.st_ctime_ns)).encode())
        size = 0
        # O contrato de sessão é plano. Recusar árvores inesperadas antes de excluir.
        for entry in sorted(path.iterdir()):
            item = entry.lstat()
            if not stat.S_ISREG(item.st_mode) or item.st_nlink != 1 or item.st_dev != info.st_dev:
                conflict("A sessão contém links ou entradas não suportadas.")
            size += item.st_size
            digest.update(str((entry.name, item.st_ino, item.st_ctime_ns, item.st_size)).encode())
        meta = _read(path / "metadata.json")
        if meta.get("session_id") != name or meta.get("session_status") not in TERMINAL:
            conflict("Sessão ativa ou sem estado terminal confirmado.")
        for file in ("capture_evidence.json", "quality_report.json"):
            other = _read(path / file)
            if other.get("session_status") in ("recording", "processing", "validating"):
                conflict("Sessão em andamento.")
        frames = _rows(path / "frames.parquet", FRAMES_SCHEMA)
        return dict(name=name, action=request.action, frames=frames, storage_bytes=size,
                    token=digest.hexdigest())

    def apply(self, request, active):
        with locked(self.root):
            if active() == request.name:
                conflict("Gravação em andamento.")
            snapshot = self.preview(request)
            if not secrets.compare_digest(snapshot.pop("token"), request.token):
                conflict("A sessão mudou. Confira os dados e confirme novamente.")
            source = self.root if request.action == "discard" else self.trash
            path = source / request.name
            try:
                with guard.session_lock(path):
                    # A trava já exclui operações vivas. O marcador de uma queda acompanha o diretório.
                    if self.preview(request)["token"] != request.token:
                        conflict("A sessão mudou. Confira os dados e confirme novamente.")
                    self._commit(request, snapshot)
            except (guard.Busy, FileNotFoundError):
                conflict("Sessão ocupada ou indisponível.")

    def _commit(self, request, snapshot):
        directory(self.home)
        directory(self.trash)
        fd = os.open(self.home / "audit.jsonl", os.O_APPEND | os.O_CREAT | os.O_WRONLY |
                     os.O_NOFOLLOW | os.O_NONBLOCK, 0o600)
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                conflict("Auditoria insegura.")
            snapshot["operation_id"] = secrets.token_hex(12)
            audit(fd, snapshot, "started")
            try:
                self._execute(request)
            except OSError:
                audit(fd, snapshot, "failed")
                conflict("Operação não concluída. Verifique o destino, permissões e a lixeira.")
            try:
                audit(fd, snapshot, "completed")
            except OSError:
                conflict("Operação realizada, mas falhou o registro final. Atualize o catálogo.")
        finally:
            os.close(fd)

    def _execute(self, request):
        flags = os.O_DIRECTORY | os.O_NOFOLLOW
        active = os.open(self.root, flags)
        try:
            trash = os.open(self.trash, flags)
            try:
                if request.action == "purge":
                    shutil.rmtree(request.name, dir_fd=trash)
                elif request.action == "restore":
                    move(trash, active, request.name)
                else:
                    move(active, trash, request.name)
            finally:
                os.close(trash)
        finally:
            os.close(active)
