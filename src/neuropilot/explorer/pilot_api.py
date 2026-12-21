"""FastAPI routes and lifecycle manager for Autonomous Pilot — Shadow Mode (E06-I1 / E06-I2).

STRICT SAFETY INVARIANT:
- Exposes ONLY Shadow Mode observation, model catalog, live monitoring, session review,
  and manual behavioral annotation endpoints.
- NEVER exposes autonomous control activation or virtual controller endpoints.
"""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import threading
from typing import Any, Callable

from fastapi import APIRouter, FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictFloat, StrictInt

from neuropilot.pilot.config import DEFAULT_PILOT_CONFIG, ShadowRuntimeConfig, load_shadow_config
from neuropilot.pilot.contracts import (
    ANNOTATION_CATEGORIES,
    INITIAL_ENGINEERING_TARGETS,
    NO_ACTUATION_POLICY,
    SHADOW_MODE_BANNER,
)
from neuropilot.pilot.model_loader import CheckpointTrustError, discover_checkpoints
from neuropilot.pilot.session import (
    SHADOW_SESSION_ID_RE,
    ShadowSessionConflictError,
    ShadowSessionLock,
    ShadowSessionManagementError,
    ShadowSessionManager,
    add_shadow_annotation,
    default_shadow_session_id,
    delete_shadow_annotation,
    discover_shadow_sessions,
    load_shadow_samples,
    load_shadow_session_detail,
    validate_shadow_session_id,
)
from neuropilot.pilot.shadow import ShadowModeRunner
from neuropilot.recorder.cli import DEFAULT_CONFIG, load_config
from neuropilot.recorder.config import WindowRegion
from neuropilot.recorder.controller import ControllerError, discover_physical_controller
from neuropilot.recorder.lock import busy as recorder_lock_busy

from .management import conflict
from .recording import monitors as discover_monitors, thumbnail as capture_thumbnail


class PilotStartRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    checkpoint_id: str = Field(min_length=1, max_length=180)
    monitor: str | None = Field(default=None, min_length=1, max_length=180)
    region: str | None = Field(default=None, pattern=r"^\d+,\d+,\d+,\d+$")
    session_id: str = Field(pattern=SHADOW_SESSION_ID_RE.pattern)
    duration_s: StrictInt | StrictFloat | None = Field(default=60, gt=0, le=3600)
    countdown_s: StrictInt = Field(default=5, ge=0, le=60)
    precision: str = Field(default="fp32", pattern=r"^(fp32|fp16_amp)$")
    record_video: StrictBool = True


class ShadowManagePreviewRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    name: str = Field(pattern=SHADOW_SESSION_ID_RE.pattern)
    action: str = Field(pattern=r"^(discard|restore|purge)$")


class ShadowManageConfirmRequest(ShadowManagePreviewRequest):
    token: str = Field(pattern=r"^[0-9a-f]{64}$")


class PilotStopRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    reason: str = Field(default="user_requested_ui", min_length=1, max_length=120)


class AnnotationCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    category: str = Field(min_length=1, max_length=120)
    start_s: StrictInt | StrictFloat = Field(ge=0)
    end_s: StrictInt | StrictFloat = Field(ge=0)
    note: str = Field(default="", max_length=500)


class AnnotationDeleteRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    annotation_id: str = Field(pattern=r"^[0-9a-f]{16}$")


def _parse_explicit_region(region_text: str) -> WindowRegion:
    x, y, w, h = [int(p) for p in region_text.split(",")]
    if w <= 0 or h <= 0 or w % 2 or h % 2:
        raise ValueError("Region width and height must be positive even integers.")
    display = os.environ.get("DISPLAY") or ":0"
    return WindowRegion(x=x, y=y, width=w, height=h, display=display, monitor_name="custom")


class PilotManager:
    """Manages at most one active Shadow Mode session without loading multiple GPU models."""

    def __init__(
        self,
        *,
        config_path: Path = DEFAULT_PILOT_CONFIG,
        sessions_root: Path | None = None,
        models_root: Path | None = None,
        experiments_root: Path | None = None,
        runner_factory: Callable[..., ShadowModeRunner] | None = None,
    ) -> None:
        self._base_config = load_shadow_config(config_path)
        self.sessions_root = (
            Path(sessions_root).resolve()
            if sessions_root is not None
            else self._base_config.resolve_path(self._base_config.shadow_sessions_root)
        )
        self.models_root = (
            Path(models_root).resolve()
            if models_root is not None
            else self._base_config.resolve_path(self._base_config.models_root)
        )
        self.experiments_root = (
            Path(experiments_root).resolve()
            if experiments_root is not None
            else self._base_config.resolve_path(self._base_config.experiments_root)
        )
        self._runner_factory = runner_factory or ShadowModeRunner
        self.management = ShadowSessionManager(self.sessions_root)
        self._lock = threading.Lock()
        self._runner: ShadowModeRunner | None = None
        self._thread: threading.Thread | None = None
        self._last_snapshot: dict[str, Any] | None = None
        self._last_error: str | None = None

    def is_active(self) -> bool:
        with self._lock:
            return self._thread is not None and self._thread.is_alive()

    def active_session_id(self) -> str | None:
        with self._lock:
            if self._thread is not None and self._thread.is_alive() and self._runner is not None:
                return self._runner.session_id
            return None

    def list_models(self) -> list[dict[str, Any]]:
        descs = discover_checkpoints(
            models_root=self.models_root,
            experiments_root=self.experiments_root,
        )
        return [d.to_dict() for d in descs]

    def options(self) -> dict[str, Any]:
        cfg, _ = load_config(DEFAULT_CONFIG)
        try:
            found = discover_physical_controller(cfg.controller.identity)
            controller = {
                "connected": True,
                "label": f"{found.name} · {found.path}",
                "name": found.name,
                "path": found.path,
            }
        except (ControllerError, OSError):
            controller = {
                "connected": False,
                "label": "Controle físico não detectado",
                "name": None,
                "path": None,
            }
        screens = []
        try:
            mon_map = discover_monitors()
        except (OSError, subprocess.SubprocessError):
            mon_map = {}
        for key, region in mon_map.items():
            try:
                image = capture_thumbnail(cfg.video, region)
            except (OSError, subprocess.SubprocessError):
                image = None
            screens.append(
                {
                    "id": key,
                    "name": region.monitor_name,
                    "width": region.width,
                    "height": region.height,
                    "x": region.x,
                    "y": region.y,
                    "image": image,
                }
            )
        base_sid = default_shadow_session_id()
        candidate_sid = base_sid
        suffix = 2
        while (self.sessions_root / candidate_sid).exists() or (self.management.trash / candidate_sid).exists():
            candidate_sid = f"{base_sid}_{suffix}"
            suffix += 1
        return {
            "banner": SHADOW_MODE_BANNER,
            "mode": "shadow_only",
            "actuation_policy": NO_ACTUATION_POLICY,
            "monitors": screens,
            "controller": controller,
            "default_session_id": candidate_sid,
            "default_checkpoint_id": self._base_config.default_checkpoint_id,
            "ui_preview_hz": self._base_config.ui_preview_hz,
            "annotation_categories": list(ANNOTATION_CATEGORIES),
            "engineering_targets": INITIAL_ENGINEERING_TARGETS,
        }

    def start(self, req: PilotStartRequest, *, recorder_active_fn: Callable[[], str | None]) -> dict[str, Any]:
        validate_shadow_session_id(req.session_id)
        if recorder_active_fn() or recorder_lock_busy():
            conflict("Já existe uma gravação do Data Recorder em andamento.")
        with self._lock:
            if self._thread is not None and not self._thread.is_alive():
                self._thread.join(timeout=1.0)
                self._thread = None
                self._runner = None
            if self._thread is not None and self._thread.is_alive():
                active_sid = self._runner.session_id if self._runner is not None else "desconhecida"
                conflict(f"Já existe uma sessão de Shadow Mode em execução ({active_sid}).")
            if ShadowSessionLock.is_locked(self.sessions_root):
                owner = ShadowSessionLock.owner_info(self.sessions_root) or {}
                owner_desc = f"sessão={owner.get('session_id', '?')}, pid={owner.get('pid', '?')}"
                conflict(f"Outro processo de Shadow Mode detém o lock ativo ({owner_desc}).")
            if (self.sessions_root / req.session_id).exists() or (self.management.trash / req.session_id).exists():
                conflict(
                    f"Sessão Shadow Mode '{req.session_id}' já existe nas sessões ativas ou na lixeira. "
                    "Informe um novo nome de sessão ou atualize as opções."
                )

            region: WindowRegion | None = None
            if req.region:
                try:
                    region = _parse_explicit_region(req.region)
                except ValueError as exc:
                    raise HTTPException(400, str(exc)) from exc
            elif req.monitor:
                try:
                    mon_map = discover_monitors()
                except (OSError, subprocess.SubprocessError) as exc:
                    raise HTTPException(503, f"Falha ao consultar monitores X11: {exc}") from exc
                region = mon_map.get(req.monitor)
                if region is None or region.width % 2 or region.height % 2:
                    conflict("Monitor indisponível ou dimensões incompatíveis. Atualize as opções.")
            else:
                raise HTTPException(400, "Informe um monitor ou região X11 para iniciar o Shadow Mode.")

            cfg = ShadowRuntimeConfig(
                **{
                    **self._base_config.to_dict(),
                    "precision": req.precision,
                    "record_video": bool(req.record_video),
                }
            )
            runner = self._runner_factory(
                config=cfg,
                checkpoint_id_or_path=req.checkpoint_id,
                session_id=req.session_id,
                duration_s=None if req.duration_s is None else float(req.duration_s),
                countdown_s=float(req.countdown_s),
                region=region,
                sessions_root=self.sessions_root,
                models_root=self.models_root,
                experiments_root=self.experiments_root,
                install_signal_handlers=False,
            )
            self._runner = runner
            self._last_error = None

            def _run_bg() -> None:
                try:
                    runner.run()
                except (CheckpointTrustError, ShadowSessionConflictError, Exception) as exc:
                    with self._lock:
                        self._last_error = f"{type(exc).__name__}: {exc}"
                finally:
                    snap = runner.live_snapshot()
                    with self._lock:
                        self._last_snapshot = snap
                        if self._runner is runner:
                            self._runner = None
                            self._thread = None

            self._thread = threading.Thread(
                target=_run_bg, name=f"neuropilot-shadow-{req.session_id}", daemon=True
            )
            self._thread.start()
        return self.status()

    def stop(self, reason: str = "user_requested_ui") -> dict[str, Any]:
        with self._lock:
            runner = self._runner
        if runner is not None:
            runner.request_stop(reason)
        return self.status()

    def shutdown(self) -> None:
        with self._lock:
            runner = self._runner
            thread = self._thread
        if runner is not None:
            runner.request_stop("server_shutdown")
        if thread is not None and thread.is_alive():
            thread.join(timeout=8.0)

    def status(self) -> dict[str, Any]:
        with self._lock:
            runner = self._runner
            thread = self._thread
            last_snap = self._last_snapshot
            last_err = self._last_error
        if runner is not None and thread is not None and thread.is_alive():
            return runner.live_snapshot()
        if last_snap is not None:
            return {**last_snap, "active": False, "last_error": last_err}
        return {
            "active": False,
            "state": "idle",
            "mode": "shadow_only",
            "banner": SHADOW_MODE_BANNER,
            "actuation_policy": NO_ACTUATION_POLICY,
            "simulator_commands_sent": 0,
            "session_id": None,
            "started_at_utc": None,
            "elapsed_s": 0.0,
            "duration_s": None,
            "stop_reason": "idle",
            "failures": [last_err] if last_err else [],
            "last_error": last_err,
            "ui_preview_hz": self._base_config.ui_preview_hz,
            "ui_preview_note": (
                f"Preview web limitado a {self._base_config.ui_preview_hz:g} Hz para preservar a inferência em {self._base_config.target_hz} Hz."
            ),
            "preview_image": None,
            "model": {"loaded": False},
            "capture": {"running": False},
            "controller": {"connected": False},
            "writer": {},
            "commands": {
                "pred": None,
                "human_causal": None,
                "human_operational": None,
                "diff_pred_minus_human": None,
            },
            "telemetry_latest": None,
            "telemetry_summary": {},
            "alerts": [],
        }


def register_pilot_routes(
    api: FastAPI,
    writes: APIRouter,
    *,
    manager: PilotManager,
    recorder_active_fn: Callable[[], str | None],
) -> None:
    """Attach Shadow Mode endpoints to Explorer FastAPI app (ZERO actuation routes)."""

    @api.get("/api/v1/pilot/models")
    def pilot_models():
        return {
            "banner": SHADOW_MODE_BANNER,
            "mode": "shadow_only",
            "actuation_policy": NO_ACTUATION_POLICY,
            "models": manager.list_models(),
            "annotation_categories": list(ANNOTATION_CATEGORIES),
            "engineering_targets": INITIAL_ENGINEERING_TARGETS,
        }

    @writes.post("/pilot/options")
    def pilot_options():
        return manager.options()

    @api.get("/api/v1/pilot/status")
    def pilot_status():
        return manager.status()

    @writes.post("/pilot/start")
    def pilot_start(req: PilotStartRequest):
        return manager.start(req, recorder_active_fn=recorder_active_fn)

    @writes.post("/pilot/stop")
    def pilot_stop(req: PilotStopRequest):
        return manager.stop(reason=req.reason)

    @api.get("/api/v1/pilot/sessions")
    def pilot_sessions():
        return {
            "banner": SHADOW_MODE_BANNER,
            "sessions": discover_shadow_sessions(manager.sessions_root),
        }

    @api.get("/api/v1/pilot/trash")
    def pilot_trash():
        try:
            return {
                "banner": SHADOW_MODE_BANNER,
                "sessions": manager.management.list_trash(),
            }
        except ShadowSessionManagementError as exc:
            conflict(str(exc))

    @writes.post("/pilot/management/preview")
    def pilot_manage_preview(req: ShadowManagePreviewRequest):
        try:
            return manager.management.preview(
                name=req.name,
                action=req.action,
                active_session_id=manager.active_session_id(),
            )
        except (ShadowSessionManagementError, ValueError) as exc:
            conflict(str(exc))

    @writes.post("/pilot/management/confirm")
    def pilot_manage_confirm(req: ShadowManageConfirmRequest):
        try:
            return manager.management.apply(
                name=req.name,
                action=req.action,
                token=req.token,
                active_session_id=manager.active_session_id(),
            )
        except (ShadowSessionManagementError, ValueError) as exc:
            conflict(str(exc))

    @api.get("/api/v1/pilot/sessions/{session_id}")
    def pilot_session_detail(session_id: str):
        try:
            detail = load_shadow_session_detail(manager.sessions_root, session_id)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        if detail is None:
            raise HTTPException(404, "Sessão Shadow Mode não encontrada.")
        return detail

    @api.get("/api/v1/pilot/sessions/{session_id}/samples")
    def pilot_session_samples(session_id: str, offset: int = 0, limit: int = 2000):
        try:
            data = load_shadow_samples(manager.sessions_root, session_id, offset=offset, limit=limit)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        if data is None:
            raise HTTPException(404, "Sessão Shadow Mode não encontrada.")
        return data

    @api.get("/api/v1/pilot/sessions/{session_id}/video")
    def pilot_session_video(session_id: str):
        try:
            validate_shadow_session_id(session_id)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        vpath = (manager.sessions_root / session_id / "session.mp4").resolve()
        if not vpath.is_relative_to(manager.sessions_root.resolve()) or not vpath.is_file():
            raise HTTPException(404, "Vídeo da sessão Shadow Mode indisponível.")
        return FileResponse(vpath, media_type="video/mp4")

    @writes.post("/pilot/sessions/{session_id}/annotations")
    def pilot_add_annotation(session_id: str, req: AnnotationCreateRequest):
        try:
            validate_shadow_session_id(session_id)
            sdir = (manager.sessions_root / session_id).resolve()
            if sdir.parent != manager.sessions_root.resolve() or not sdir.is_dir():
                raise HTTPException(404, "Sessão Shadow Mode não encontrada.")
            item = add_shadow_annotation(
                sdir,
                category=req.category,
                start_s=float(req.start_s),
                end_s=float(req.end_s),
                note=req.note,
            )
            return {"ok": True, "annotation": item}
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc

    @writes.post("/pilot/sessions/{session_id}/annotations/delete")
    def pilot_delete_annotation(session_id: str, req: AnnotationDeleteRequest):
        try:
            validate_shadow_session_id(session_id)
        except ValueError as exc:
            raise HTTPException(400, str(exc)) from exc
        sdir = (manager.sessions_root / session_id).resolve()
        if sdir.parent != manager.sessions_root.resolve() or not sdir.is_dir():
            raise HTTPException(404, "Sessão Shadow Mode não encontrada.")
        removed = delete_shadow_annotation(sdir, req.annotation_id)
        if not removed:
            raise HTTPException(404, "Anotação não encontrada.")
        return {"ok": True}
