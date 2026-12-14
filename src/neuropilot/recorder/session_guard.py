"""Coordenação entre processos. As travas pertencem ao descritor aberto, inclusive entre threads."""
from contextlib import contextmanager
import fcntl
import os
from pathlib import Path
import stat

CURATION = ".curation.pending"
VALIDATION = ".validation.pending"


class Busy(RuntimeError):
    pass


@contextmanager
def session_lock(path: Path, *, read=False, wait=False):
    fd = os.open(path, os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        try:
            fcntl.flock(fd, (fcntl.LOCK_SH if read else fcntl.LOCK_EX) | (0 if wait else fcntl.LOCK_NB))
        except BlockingIOError:
            raise Busy("Sessão em uso. Tente novamente.") from None
        if not os.path.samestat(os.fstat(fd), path.lstat()):
            raise Busy("A sessão mudou.")
        yield fd
    finally:
        os.close(fd)


@contextmanager
def validation_slot(directory: Path, *, wait=False):
    # Uma vaga por área de dados (pai de sessions). Não disputa o flock da lixeira
    # na própria raiz, nem mantém arquivos de trava nos artefatos.
    area = directory.absolute().parent.parent
    with session_lock(area, wait=wait):
        yield


def stamp(path):
    try:
        s = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(s.st_mode) or s.st_nlink != 1:
        raise Busy("Artefato inseguro.")
    return s.st_dev, s.st_ino, s.st_ctime_ns, s.st_size


def snapshot(path):
    st = path.lstat()
    return st.st_dev, st.st_ino, st.st_ctime_ns, {p.name: stamp(p) for p in path.iterdir()}


def incomplete(path):
    return any(stamp(path / item) is not None for item in (CURATION, VALIDATION))


def begin(path, fd, marker):
    # Vazio para não alterar o total de bytes calculado pelo validador.
    if stamp(path / marker) is None:
        handle = os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY | os.O_NOFOLLOW,
                         0o600, dir_fd=fd)
        try:
            os.fsync(handle)
        finally:
            os.close(handle)
    os.fsync(fd)


def finish(fd, marker):
    os.fsync(fd)
    os.unlink(marker, dir_fd=fd)
    try:
        os.fsync(fd)
    except OSError:
        os.close(os.open(marker, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600, dir_fd=fd))
        raise
