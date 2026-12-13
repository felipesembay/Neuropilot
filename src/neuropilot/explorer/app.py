from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from starlette.middleware.trustedhost import TrustedHostMiddleware

from neuropilot.recorder.config import StorageConfig

from .catalog import discover, lookup
from .contracts import Details, Session

PROJECT = Path(__file__).resolve().parents[3]


def create_app(root: Path | None = None) -> FastAPI:
    sessions = (root or PROJECT / StorageConfig().sessions_root).resolve()
    api = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    api.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1"])

    @api.get("/api/v1/sessions", response_model=list[Session])
    def list_sessions():
        return discover(sessions)

    @api.get("/api/v1/sessions/{session_id}")
    def details(session_id: str) -> Details:
        session = lookup(sessions, session_id)
        if session is None:
            raise HTTPException(404, "Sessão indisponível")
        return session

    dist = PROJECT / "frontend" / "dist"
    if dist.is_dir():
        api.mount("/", StaticFiles(directory=dist, html=True))
    return api


app = create_app()
