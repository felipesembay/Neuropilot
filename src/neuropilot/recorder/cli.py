"""CLI do Data Recorder: devices, check, record, validate, report."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
import logging
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time

from neuropilot.recorder.config import (
    CURRENT_SCHEMAS,
    ClockSamplingConfig,
    ControllerConfig,
    RecorderConfig,
    SessionPaths,
    SessionState,
    StorageConfig,
    ValidationConfig,
    VideoConfig,
    WindowRegion,
)
from neuropilot.recorder.controller import ControllerError, discover_physical_controller
from neuropilot.recorder import session_guard as guard
from neuropilot.recorder.lock import RecorderBusy, recorder_lock
from neuropilot.recorder.session import RecordingSession, SessionError, default_session_id
from neuropilot.recorder.storage import (
    GIB,
    StorageError,
    has_free_space,
    write_json_atomic,
)
from neuropilot.recorder.validator import (
    ValidationError,
    publish_verdict,
    published_conflict,
    validate_session,
)
from neuropilot.recorder.window import WindowDiscoveryError, resolve_region

DEFAULT_CONFIG = Path(__file__).resolve().parents[3] / "configs" / "recorder_default.json"
EXIT_OK, EXIT_ERROR, EXIT_USAGE = 0, 1, 2
EXIT_REJECTED, EXIT_NOT_ELIGIBLE = 3, 6
EXIT_BY_STATE = {
    SessionState.COMPLETED: EXIT_OK,
    SessionState.REJECTED: 3,
    SessionState.FAILED: 4,
    SessionState.INTERRUPTED: 5,
}
_SECTIONS = {
    "video": VideoConfig,
    "clock": ClockSamplingConfig,
    "storage": StorageConfig,
    "controller": ControllerConfig,
    "validation": ValidationConfig,
}


class CliError(RuntimeError):
    pass


def load_config(path: Path) -> tuple[RecorderConfig, dict]:
    """Lê o JSON; chave desconhecida ou valor inválido interrompe (sem padrão silencioso)."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        capture = data.pop("capture", {})
        unknown = set(data) - set(_SECTIONS) - {"countdown_s", "duration_s"}
        unknown |= set(capture) - {"window_name"}
        if unknown:
            raise CliError(f"Chaves desconhecidas em {path}: {sorted(unknown)}")
        sections = {name: cls(**data.pop(name, {})) for name, cls in _SECTIONS.items()}
        return RecorderConfig(**sections, **data), capture
    except (OSError, ValueError, TypeError, AttributeError) as exc:
        raise CliError(f"Configuração inválida ({path}): {exc}") from exc


def _parse_region(text: str, display: str) -> WindowRegion:
    try:
        x, y, width, height = (int(part) for part in text.split(","))
    except ValueError as exc:
        raise CliError("--region deve ser X,Y,LARGURA,ALTURA") from exc
    return WindowRegion(x=x, y=y, width=width, height=height, display=display)


def _region(args, capture: dict) -> WindowRegion:
    display = os.environ.get("DISPLAY") or ":0"
    explicit = _parse_region(args.region, display) if args.region else None
    window_id = int(args.window_id, 0) if args.window_id else None
    name = args.window_name or (None if explicit or window_id else capture.get("window_name"))
    return resolve_region(explicit=explicit, window_id=window_id, window_name=name, display=display)


def cmd_devices(args) -> int:
    config, _ = load_config(args.config)
    found = discover_physical_controller(config.controller.identity)
    print(json.dumps(found.to_metadata_dict(), indent=2, ensure_ascii=False))
    return EXIT_OK


def cmd_check(args) -> int:
    config, capture = load_config(args.config)
    if args.output_dir:
        config = replace(config, storage=replace(config.storage, sessions_root=args.output_dir))
    results: list[tuple[str, bool, str]] = []

    def check(name: str, probe) -> None:
        try:
            ok, detail = probe()
        except Exception as exc:
            ok, detail = False, str(exc)
        results.append((name, ok, detail))

    def encoder():
        out = subprocess.run(
            ["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True, timeout=10
        ).stdout
        return config.video.encoder in out, config.video.encoder

    def disk():
        root = Path(config.storage.sessions_root).resolve()
        while not root.exists():
            root = root.parent
        free = shutil.disk_usage(root).free / GIB
        detail = f"{free:.1f} GiB livres"
        estimate = config.storage.estimate_required_gib(config.duration_s)
        if estimate is not None:
            detail += f"; sessão estimada em {estimate:.2f} GiB"
        return has_free_space(root, config.storage, starting=True), detail

    def region():
        found = _region(args, capture)
        return True, f"{found.width}x{found.height}+{found.x},{found.y} em {found.display}"

    for tool in ("ffmpeg", "ffprobe", "xwininfo"):
        check(tool, lambda tool=tool: (shutil.which(tool) is not None, shutil.which(tool) or "ausente"))
    check("encoder", encoder)
    check("disco", disk)
    check("controle", lambda: (True, discover_physical_controller(config.controller.identity).path))
    if args.region or args.window_id or args.window_name or capture.get("window_name"):
        check("região", region)
    for name, ok, detail in results:
        print(f"[{'OK' if ok else 'FALHA'}] {name}: {detail}")
    return EXIT_OK if all(ok for _, ok, _ in results) else EXIT_ERROR


def cmd_record(args) -> int:
    config, capture = load_config(args.config)
    changes: dict = {"session_id": args.name or default_session_id()}
    if args.duration is not None:
        if args.duration <= 0:
            raise CliError("--duration deve ser positivo.")
        changes["duration_s"] = args.duration
    if args.output_dir:
        changes["storage"] = replace(config.storage, sessions_root=args.output_dir)
    config = replace(config, **changes)
    countdown = config.countdown_s if args.countdown is None else args.countdown

    session: RecordingSession | None = None

    def on_signal(signum, _frame):
        if session is None:
            raise KeyboardInterrupt
        print(f"\n{signal.Signals(signum).name}: encerrando com segurança, aguarde...", flush=True)
        session.request_stop(signal.Signals(signum).name.lower())

    def on_operator_stop(_signum, _frame):
        if session is None:
            raise KeyboardInterrupt
        session.request_operator_stop()

    with recorder_lock(config.session_id):
        previous = {s: signal.signal(s, on_signal) for s in (signal.SIGINT, signal.SIGTERM)}
        signal.signal(signal.SIGUSR1, on_operator_stop)
        try:
            for remaining in range(countdown, 0, -1):
                print(f"Gravação em {remaining} s (Ctrl+C cancela)", flush=True)
                time.sleep(1)
            session = RecordingSession(config, _region(args, capture))
            print(
                f"Gravando {config.session_id} "
                f"({'até Ctrl+C ou SIGUSR1' if config.duration_s is None else f'{config.duration_s} s'})...",
                flush=True,
            )
            outcome = session.run()
        except KeyboardInterrupt:
            print("Cancelado antes de iniciar; nada foi gravado.")
            return EXIT_BY_STATE[SessionState.INTERRUPTED]
        finally:
            for signum, handler in previous.items():
                signal.signal(signum, handler)
            # Um SIGUSR1 repetido após o fim não pode matar o processo (ação padrão).
            signal.signal(signal.SIGUSR1, signal.SIG_IGN)
    print(f"Sessão: {outcome.session_dir}")
    print(f"Estado: {outcome.state.value} (encerramento: {outcome.stop_reason})")
    print(f"Elegível para treinamento: {'sim' if not outcome.rejection_reasons else 'não'}")
    for reason in outcome.rejection_reasons:
        print(f"  - {reason}")
    return EXIT_BY_STATE[outcome.state]


def _verdict_exit(report: dict) -> int:
    if report["execution_errors"] and not report["terminal_rejection"]:
        return EXIT_ERROR
    if report["eligible_for_training"]:
        return EXIT_OK
    return EXIT_NOT_ELIGIBLE if report["technical_status"] == "approved" else EXIT_REJECTED


def _print_report(report: dict) -> None:
    video, frames = report.get("video") or {}, report.get("frames") or {}
    controller = report.get("controller") or {}
    evidence = controller.get("recorder_evidence") or {}
    sync, semantic = report.get("synchronization") or {}, report.get("semantic") or {}
    storage, integrity = report.get("storage") or {}, report.get("integrity") or {}

    def show(value: object) -> object:
        return "indisponível" if value is None else value

    def line(name: str, value: object) -> None:
        print(f"{name}: {show(value)}")

    for key in ("session_status", "stop_reason", "technical_status", "semantic_review",
                "eligible_for_training", "rejection_reasons", "duration_s"):
        line(key, report.get(key))
    for key in ("frames", "effective_fps", "min_local_fps", "interval_ms", "gaps",
                "timestamp_regressions", "zero_intervals", "duplicate_content_frames",
                "max_pts_error_ns", "max_conversion_uncertainty_ns"):
        line(f"video.{key}", video.get(key))
    for key, value in frames.items():
        line(f"frames.{key}", value)
    for key in ("effective_snapshot_hz_from_artifacts", "events", "snapshots",
                "event_receive_latency_ms"):
        line(f"controller.{key}", controller.get(key))
    line("controller.missed_deadlines", evidence.get("missed_deadlines_count"))
    line("controller.snapshot_jitter_ms", evidence.get("snapshot_abs_jitter_ms"))
    line("delta_ns_ms", sync.get("delta_ns_ms"))
    line("control_age_ms", sync.get("control_age_ms"))
    line("force_feedback", (report.get("force_feedback") or {}).get("status"))
    line("semantic.content_digest", semantic.get("content_digest"))
    line("restart_markers", semantic.get("restart_markers_total"))
    line("integrity", {name: item.get("checksum") for name, item in
                       (integrity.get("artifacts") or {}).items()})
    line("storage.mb_per_min", storage.get("mb_per_min"))
    line("shutdown", report.get("shutdown"))


def cmd_validate(args) -> int:
    """Anotações externas ou --output-dir não promovem a sessão; rejeição estrutural persiste."""
    session_dir = Path(args.session_dir)
    paths = SessionPaths(session_dir)
    local = args.output_dir is None and args.annotations is None
    try:
        with guard.session_lock(session_dir) as fd, guard.validation_slot(session_dir):
            if guard.stamp(session_dir / guard.CURATION) is not None:
                raise CliError("Curadoria interrompida. Recupere pelo Explorer.")
            writable = False
            if paths.metadata.is_file():
                try:
                    meta = json.loads(paths.metadata.read_text(encoding="utf-8"))
                    if isinstance(meta, dict) and meta.get("session_status") in (
                            "recording", "processing", "validating"):
                        raise CliError("Sessão ainda em andamento.")
                    writable = local and isinstance(meta, dict) and meta.get("schema_version") in CURRENT_SCHEMAS
                except ValueError:
                    pass
            if writable:
                guard.begin(session_dir, fd, guard.VALIDATION)
            original = guard.snapshot(session_dir)
            external = guard.stamp(args.annotations) if args.annotations else None
            report = validate_session(session_dir, annotations_path=args.annotations)
            if original != guard.snapshot(session_dir) or (
                    args.annotations and external != guard.stamp(args.annotations)):
                raise CliError("Sessão alterada durante a validação.")
            publish_verdict(session_dir, report, update_report=local)
            if writable and not report["execution_errors"]:
                guard.finish(fd, guard.VALIDATION)
    except (guard.Busy, OSError) as exc:
        raise CliError(str(exc)) from exc
    _print_report(report)
    if args.output_dir:
        output = Path(args.output_dir)
        try:
            inside = output.resolve() == session_dir.resolve()
            if not inside:
                output.mkdir(parents=True, exist_ok=True)
                write_json_atomic(output / paths.quality_report.name, report)
        except (OSError, RuntimeError) as exc:
            raise CliError(
                f"Falha ao exportar para {output} (decisão local mantida): {exc}") from exc
        if inside:
            raise CliError("Escolha um --output-dir fora da sessão.")
    return _verdict_exit(report)


def cmd_report(args) -> int:
    """Apresenta um quality_report.json definitivo (diretório ou arquivo)."""
    path = Path(args.session_dir)
    if path.is_dir():
        path = SessionPaths(path).quality_report
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise CliError(f"quality_report.json indisponível: {exc}") from exc
    if not isinstance(report, dict) or report.get("provisional") is not False:
        raise CliError("Relatório provisório ou inválido; use o comando validate.")
    if path.name == SessionPaths(path.parent).quality_report.name:
        try:
            if guard.incomplete(path.parent):
                raise CliError("Operação incompleta. Confira a validação ou curadoria pendente.")
        except (OSError, guard.Busy) as exc:
            raise CliError(str(exc)) from exc
        conflict = published_conflict(path.parent, report)
        if conflict:
            raise CliError(f"Registros da sessão inconsistentes ({conflict}); use validate.")
    _print_report(report)
    return EXIT_OK


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="record_session", description="NeuroPilot Data Recorder")
    commands = parser.add_subparsers(dest="command", required=True)

    def add(name: str, handler, help_text: str) -> argparse.ArgumentParser:
        sub = commands.add_parser(name, help=help_text)
        sub.set_defaults(handler=handler)
        sub.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
        return sub

    def add_target(sub: argparse.ArgumentParser) -> None:
        group = sub.add_mutually_exclusive_group()
        group.add_argument("--region", help="X,Y,LARGURA,ALTURA")
        group.add_argument("--window-id", help="ID X11 (ex.: 0x3a00007)")
        group.add_argument("--window-name", help="trecho único do título da janela")
        sub.add_argument("--output-dir", help="diretório raiz das sessões")

    add("devices", cmd_devices, "mostra o controle físico reconhecido")
    add_target(add("check", cmd_check, "verifica pré-requisitos sem gravar"))
    record = add("record", cmd_record, "grava uma sessão")
    add_target(record)
    record.add_argument("--name", help="nome da sessão (padrão: data e hora)")
    record.add_argument("--duration", type=float, help="segundos")
    record.add_argument("--countdown", type=int, help="segundos antes de gravar")
    validate = add("validate", cmd_validate,
                   "valida a sessão (saída 0 elegível, 6 aprovada e não elegível, 3 rejeitada)")
    validate.add_argument("session_dir")
    validate.add_argument("--annotations", type=Path, help="annotations.jsonl fora da sessão")
    validate.add_argument("--output-dir", help="grava o relatório aqui, sem tocar na sessão")
    add("report", cmd_report, "resumo do quality_report.json").add_argument("session_dir")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    try:
        return args.handler(args)
    except (CliError, SessionError, ValidationError, ControllerError, WindowDiscoveryError, StorageError, RecorderBusy, ValueError) as exc:
        print(f"Erro: {exc}", file=sys.stderr)
        return EXIT_ERROR
