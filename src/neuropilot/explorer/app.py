import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
import secrets
import subprocess

from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from neuropilot.recorder import editing
from neuropilot.recorder.config import StorageConfig
from neuropilot.recorder.lock import busy

from .replay_api import router
from .analytics_api import router as analytics_router
from .curation_api import register
from .catalog import discover, lookup
from .contracts import Details, Session
from .management import Action, Confirmation, Management, conflict
from .pilot_api import PilotManager, register_pilot_routes
from .recording import PROJECT, Recorder, Start, Stop, options, preflight


def create_app(
    root: Path | None = None,
    *,
    pilot_manager: PilotManager | None = None,
) -> FastAPI:
    sessions = (root or PROJECT / StorageConfig().sessions_root).absolute()
    storage = Management(sessions)
    recorder = Recorder(storage)
    pilot = pilot_manager or PilotManager()
    launching = asyncio.Lock()
    token = secrets.token_hex(32)

    @asynccontextmanager
    async def lifespan(app):
        editing.recover(storage.home, sessions)
        yield
        pilot.shutdown()
        recorder.stop(normal=False)  # encerrar o servidor é interrupção, não fim normal
        if recorder.process:
            await asyncio.to_thread(recorder.process.wait)

    api = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
    api.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1"])
    api.state.recorder = recorder
    api.state.pilot = pilot

    @api.middleware("http")
    async def local(request: Request, call_next):
        server = request.scope.get("server")
        port = server[1] if server and server[1] not in (None, 80) else 8765
        request.state.authority = f"127.0.0.1:{port}"
        if request.headers.getlist("host") not in (["127.0.0.1"], [request.state.authority]):
            return Response(status_code=400)
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-store"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'; object-src 'none'"
        )
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Cross-Origin-Resource-Policy"] = "same-origin"
        return response

    @api.exception_handler(OSError)
    @api.exception_handler(subprocess.SubprocessError)
    async def unavailable(request, error):
        return JSONResponse({"detail": "Falha local de E/S ou ferramenta indisponível. Verifique X11 e permissões."},
                            status_code=503)

    @api.get("/api/v1/csrf")
    async def csrf():
        return {"token": token}

    async def guard(request: Request):
        headers = request.headers
        if (headers.getlist("host") != [request.state.authority]
                or headers.getlist("origin") != [f"http://{request.state.authority}"]
                or headers.get("sec-fetch-site", "same-origin") != "same-origin"
                or headers.get("content-type", "").split(";")[0] != "application/json"
                or not secrets.compare_digest(headers.get("x-csrf-token", "").encode(), token.encode())):
            raise HTTPException(403, "Origem ou token inválido. Atualize a página.")

    writes = APIRouter(prefix="/api/v1", dependencies=[Depends(guard)])

    @api.get("/api/v1/sessions", response_model=list[Session])
    def list_sessions():
        storage.check_roots()
        return discover(sessions)

    @api.get("/api/v1/sessions/{session_id}")
    def details(session_id: str) -> Details:
        storage.check_roots()
        session = lookup(sessions, session_id)
        if session is None:
            raise HTTPException(404, "Sessão indisponível")
        return session

    @api.get("/api/v1/trash", response_model=list[Session])
    def trash():
        storage.check_roots()
        return discover(storage.trash)

    @api.get("/api/v1/trash/{session_id}")
    def discarded(session_id: str) -> Details:
        storage.check_roots()
        session = lookup(storage.trash, session_id)
        if session is None:
            raise HTTPException(404, "Sessão indisponível")
        return session

    @writes.post("/management/preview")
    def preview(action: Action):
        return storage.preview(action)

    @writes.post("/management/confirm")
    def confirm(action: Confirmation):
        storage.apply(action, recorder.active_name)
        return {"ok": True}

    @writes.post("/recording/options")
    def setup():
        storage.check_roots()
        if message := (recorder.active_name() and "Gravação em andamento.") or busy():
            conflict(message)
        return options(sessions)

    @api.get("/api/v1/recording")
    async def status():
        return recorder.status()

    @writes.post("/recording/start")
    async def start(request: Start):
        if launching.locked() or recorder.active_name() or pilot.is_active():
            conflict("Já existe uma gravação, verificação ou Shadow Mode em andamento.")
        async with launching:
            storage.check_roots()
            if message := busy():
                conflict(message)
            target = await asyncio.to_thread(preflight, request, sessions)
            recorder.start(request, target)
            return recorder.status()

    @writes.post("/recording/stop")
    async def stop(request: Stop):
        if request.job != recorder.job:
            conflict("A gravação mudou. Atualize a página.")
        recorder.stop()
        return recorder.status()

    register(api, writes, storage)
    register_pilot_routes(api, writes, manager=pilot, recorder_active_fn=recorder.active_name)
    api.include_router(writes)
    api.include_router(router(storage))
    api.include_router(analytics_router(storage))
    dist = PROJECT / "frontend" / "dist"
    if dist.is_dir():
        api.mount("/", StaticFiles(directory=dist, html=True))
    return api


app = create_app()
