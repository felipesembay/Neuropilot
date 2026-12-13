"""Leitura dos relatórios publicados e dos rodapés Parquet. Nunca publica decisões."""

import json
import re
import sys
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from neuropilot.recorder.config import SCHEMA_VERSION, SessionPaths
from neuropilot.recorder.storage import ACTIONS_SCHEMA, FEEDBACK_SCHEMA, FRAMES_SCHEMA
from neuropilot.recorder.validator import published_conflict, validate_session

from .contracts import Details

SESSION_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}")


def _read(path: Path) -> dict:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _text(value) -> str | None:
    return value if isinstance(value, str) else None


def _number(value) -> float | None:
    if type(value) in (int, float) and 0 <= value <= sys.float_info.max:
        return float(value)
    return None


def _count(value, total: int | None) -> int | None:
    if type(value) is int and total is not None and 0 <= value <= total:
        return value
    return None


def _rows(path: Path, schema: pa.Schema) -> int | None:
    try:
        with pq.ParquetFile(path) as table:
            if table.schema_arrow.equals(schema):
                return table.metadata.num_rows
    except (OSError, pa.ArrowException, ValueError):
        pass
    return None


def _inspect(paths: SessionPaths, size: int) -> Details:
    name = paths.session_dir.name
    meta = _read(paths.metadata)
    report = _read(paths.quality_report)
    evidence = _read(paths.capture_evidence)
    version = _text(meta.get("schema_version"))
    legacy = "1.3" in (version, evidence.get("schema_version"))
    total = _rows(paths.frames, FRAMES_SCHEMA)
    frames = report.get("frames")
    frames = frames if isinstance(frames, dict) else {}
    candidates = _count(frames.get("training_candidates"), total)
    valid = _count(frames.get("temporally_valid"), total)
    excluded = _count(frames.get("semantically_excluded"), total)
    technical = report.get("technical_status")
    review = report.get("semantic_review")
    status = _text(meta.get("session_status")) or "unknown"
    reasons = []
    for source in (report, meta):
        values = source.get("rejection_reasons")
        if isinstance(values, list):
            reasons.extend(v for v in values if isinstance(v, str))

    if legacy:
        reasons.append("legacy_schema_ineligible")
    if not meta or not report:
        reasons.append("incomplete_session")
    if paths.rejection.exists() or meta.get("terminal_rejection") or report.get("terminal_rejection"):
        reasons.append("terminal_structural_rejection")
    definitive = report.get("provisional") is False
    if meta.get("session_id") != name or published_conflict(paths.session_dir, report):
        reasons.append("catalog_conflict")
    if definitive and (
        report.get("session_id") != name
        or report.get("schema_version") != version
        or evidence.get("session_id") != name
        or evidence.get("schema_version") != version
        or report.get("session_status") != status
        or report.get("eligible_for_training") is not meta.get("eligible_for_training")
        or type(report.get("eligible_for_training")) is not bool
        or _count(frames.get("total"), total) != total
        or (technical == "approved" and (
            total is None or valid is None or excluded is None or candidates is None
            or not max(0, valid - excluded) <= candidates <= min(valid, total - excluded)
            or report.get("technical_reasons") or report.get("execution_errors")
        ))
    ):
        reasons.append("catalog_conflict")
    if not legacy and (not definitive or not evidence or version != SCHEMA_VERSION):
        reasons.append("incomplete_session")
    if report.get("eligible_for_training") is True and (
        reasons or status != "completed" or evidence.get("session_status") != status
        or technical != "approved" or review != "approved" or not candidates
        or meta.get("rejection_reasons") != [] or report.get("rejection_reasons") != []
    ):
        reasons.append("catalog_conflict")

    # Leitura de um parecer positivo exige confirmação oficial, inclusive do
    # digest da revisão atual. Uma leitura nunca chama publish_verdict().
    eligible = False
    if not reasons and report.get("eligible_for_training") is True:
        try:
            current = validate_session(paths.session_dir)
            eligible = (current["eligible_for_training"] is True
                        and current["frames"]["training_candidates"] == candidates
                        and candidates is not None and candidates > 0
                        and technical == "approved" and review == "approved")
            if not eligible:
                reasons.extend(current["rejection_reasons"] or ["catalog_conflict"])
                review = current["semantic_review"]
                technical = current["technical_status"]
        except (OSError, ValueError, RuntimeError, TypeError, KeyError, pa.ArrowException):
            reasons.append("validation_unavailable")

    video = report.get("video")
    video = video if isinstance(video, dict) else {}
    duration = _number(report.get("duration_s"))
    fps = _number(video.get("effective_fps"))
    if duration is None and fps and total:
        duration = _number((total - 1) / fps)
    return Details(
        session_id=name, schema_version=version, legacy=legacy,
        started_at=_text(meta.get("started_at")), session_status=status,
        technical_status=technical if technical in ("approved", "rejected") else "unknown",
        semantic_review=review if review in ("approved", "pending", "invalid_annotations") else "unknown",
        eligible_for_training=eligible, frames=total, training_candidates=candidates,
        eligible_frames=candidates if eligible else 0, duration_s=duration,
        storage_bytes=size, rejection_reasons=list(dict.fromkeys(reasons)),
        resolution=_text(meta.get("resolution")), effective_fps=fps,
        temporal_valid=valid, excluded=excluded,
        actions=_rows(paths.actions, ACTIONS_SCHEMA), feedback=_rows(paths.feedback, FEEDBACK_SCHEMA),
    )


def lookup(root: Path, name: str) -> Details | None:
    if not SESSION_ID.fullmatch(name):
        return None
    directory = root / name
    try:
        if directory.is_symlink() or not directory.is_dir() or directory.resolve().parent != root:
            return None
        entries = list(directory.iterdir())
        if any(entry.is_symlink() or not (entry.is_file() or entry.is_dir()) for entry in entries):
            return None
        paths = SessionPaths(directory)
        if not (paths.metadata.is_file() or paths.capture_evidence.is_file()):
            return None
        size = sum(entry.stat().st_size for entry in entries if entry.is_file())
        return _inspect(paths, size)
    except OSError:
        return None


def discover(root: Path) -> list[Details]:
    if not root.is_dir():
        return []
    return [session for path in sorted(root.iterdir()) if (session := lookup(root, path.name))]
