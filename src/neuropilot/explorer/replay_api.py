import asyncio
import hashlib
import stat
import subprocess

from fastapi import APIRouter, HTTPException, Query, Request, Response
from fastapi.responses import FileResponse

from neuropilot.recorder import session_guard as guard
from neuropilot.recorder.config import SessionPaths
from .catalog import SESSION_ID, _read
from .contracts import ReplayManifest, ReplayPage
from .management import TERMINAL
from .replay import artifact, index, samples
from .frame_decoder import image

ERRORS = (OSError, ValueError, TypeError, IndexError, KeyError, subprocess.SubprocessError)


def resolve(storage, name, revision=None):
    storage.check_roots()
    if not SESSION_ID.fullmatch(name):
        raise HTTPException(404)
    directory = storage.root / name
    paths = SessionPaths(directory)
    try:
        if not stat.S_ISDIR(directory.lstat().st_mode):
            raise HTTPException(404)
        fingerprint = [name]
        for file in sorted(directory.iterdir()):
            info = file.lstat()
            if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
                raise HTTPException(404)
            fingerprint.append((file.name, info.st_dev, info.st_ino, info.st_size, info.st_ctime_ns))
        meta = _read(paths.metadata)
        if meta.get("session_id") != name or not paths.video.is_file():
            raise HTTPException(404, "Vídeo indisponível")
        if meta.get("session_status") not in TERMINAL:
            raise HTTPException(409, "Sessão em andamento ou incompleta")
    except OSError:
        raise HTTPException(404)
    version = hashlib.sha256(repr(fingerprint).encode()).hexdigest()
    if revision is not None and version != revision:
        raise HTTPException(409, "Sessão alterada", headers={"X-Replay-Conflict": "stale"})
    return paths, version


def router(storage):
    api = APIRouter(prefix="/api/v1/sessions/{name}/replay")

    @api.get("/manifest", response_model=ReplayManifest)
    def manifest(name: str):
        paths, revision = resolve(storage, name)
        try:
            pts, tb = index(paths, revision)
            return dict(revision=revision, count=len(pts), time_base=tb, first="0", last=str(pts[-1]))
        except ERRORS:
            return dict(revision=revision, count=0, reason="Índice ou origem temporal indisponível")

    @api.api_route("/video", methods=["GET", "HEAD"])
    async def video(name: str, revision: str):
        paths, _ = resolve(storage, name, revision)
        return PinnedVideo(paths.video, storage, name, revision)

    @api.get("/index", response_model=list[str])
    def timestamps(name: str, revision: str, start: int = Query(0, ge=0)):
        paths, _ = resolve(storage, name, revision)
        try:
            pts, _ = index(paths, revision)
            return [str(t) for t in pts[start:start+32768]]
        except ERRORS:
            raise HTTPException(409, "Índice indisponível")

    @api.get("/samples", response_model=ReplayPage)
    def page(name: str, revision: str, start: int = Query(0, ge=0), limit: int = Query(512, ge=1, le=2048)):
        storage.check_roots()
        if not SESSION_ID.fullmatch(name):
            raise HTTPException(404)
        try:
            with guard.session_lock(storage.root / name, read=True):
                paths, _ = resolve(storage, name, revision)
                result = samples(paths, revision, start, limit)
                resolve(storage, name, revision)
                return result
        except guard.Busy:
            raise HTTPException(409, "Sessão ocupada", headers={"X-Replay-Conflict": "busy"})
        except FileNotFoundError:
            raise HTTPException(404)
        except ERRORS:
            raise HTTPException(409, "Amostras indisponíveis ou inconsistentes",
                                headers={"X-Replay-Conflict": "samples"})

    @api.get("/frames/{frame}/image")
    async def exact(name: str, revision: str, frame: int, request: Request):
        paths, _ = resolve(storage, name, revision)
        try:
            pts, tb = await asyncio.to_thread(index, paths, revision)
            if not 0 <= frame < len(pts):
                raise HTTPException(404)
            png = await image(paths.video, revision, frame, pts[frame], tb, request)
            resolve(storage, name, revision)
            return Response(png, media_type="image/png",
                            headers={"X-Frame-Id": str(frame), "X-Pts-Ns": str(pts[frame])})
        except ERRORS:
            raise HTTPException(409, "Frame indisponível")

    return api


class PinnedVideo(FileResponse):
    def __init__(self, path, storage, name, revision):
        super().__init__(path, media_type="video/mp4")
        self.storage, self.name, self.revision = storage, name, revision

    async def __call__(self, scope, receive, send):
        with artifact(self.path) as stream:
            resolve(self.storage, self.name, self.revision)
            self.path = f"/proc/self/fd/{stream.fileno()}"
            await super().__call__(scope, receive, send)
