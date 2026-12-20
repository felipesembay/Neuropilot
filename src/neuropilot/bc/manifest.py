"""Experimental manifest, provenance verification, and cross-split leakage guards."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from neuropilot.bc.config import ACTIVE_SPLITS, ALL_SPLITS
from neuropilot.recorder import segments as seg
from neuropilot.recorder import session_guard as guard
from neuropilot.recorder.config import CURRENT_SCHEMAS, SessionPaths
from neuropilot.recorder.validator import file_digest, published_conflict

MANIFEST_SCHEMA_VERSION = "1.0"
KEY_SOURCE_ARTIFACTS = (
    "session.mp4",
    "frames.parquet",
    "actions.parquet",
    "dataset.parquet",
    "capture_evidence.json",
    "metadata.json",
    "quality_report.json",
)


class ManifestError(RuntimeError):
    """Base error for BC experimental manifest validation."""


class ProvenanceLeakageError(ManifestError):
    """Two active splits share a recording origin or identical video provenance."""


class SnapshotStaleOrRevokedError(ManifestError):
    """Source session changed, became corrupted, or lost official eligibility."""


def canonical_json_sha256(obj: Any) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def read_session_provenance(
    session_dir: Path,
    *,
    split: str,
    map_name: str | None,
    eligible_segments: list[list[int]] | None = None,
    segment_meta: list[dict[str, Any]] | None = None,
    sampled_frames: int | None = None,
    verified_report: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Extract cryptographic identity and provenance of a real session directory."""
    if split not in ALL_SPLITS:
        raise ManifestError(f"Unknown split {split!r}")
    sdir = Path(session_dir)
    paths = SessionPaths(sdir)
    if not paths.metadata.is_file() or not paths.capture_evidence.is_file() or not paths.quality_report.is_file():
        raise ManifestError(f"Session {sdir.name} is missing required metadata/evidence/report files.")

    meta = json.loads(paths.metadata.read_text(encoding="utf-8"))
    evidence = json.loads(paths.capture_evidence.read_text(encoding="utf-8"))
    report = verified_report or json.loads(paths.quality_report.read_text(encoding="utf-8"))
    edit_manifest = seg.load(paths) if paths.edit_manifest.exists() else None

    if meta.get("session_id") != sdir.name or evidence.get("session_id") != sdir.name:
        raise ManifestError(f"Session ID mismatch inside directory {sdir.name}.")

    original_session_id = (
        edit_manifest["original"]["session_id"] if edit_manifest is not None else meta["session_id"]
    )
    orig_mp4_sha = ((evidence.get("checksums") or {}).get("session.mp4") or {}).get("sha256")
    if not orig_mp4_sha:
        raise ManifestError(f"Session {sdir.name} lacks original session.mp4 SHA-256 in capture_evidence.json.")

    artifacts: dict[str, dict[str, Any]] = {}
    for name in KEY_SOURCE_ARTIFACTS:
        p = sdir / name
        if p.is_file():
            artifacts[name] = file_digest(p)
    if paths.edit_manifest.is_file():
        artifacts["edit_manifest.json"] = file_digest(paths.edit_manifest)
    if paths.annotations.is_file():
        artifacts["annotations.jsonl"] = file_digest(paths.annotations)

    return {
        "session_id": meta["session_id"],
        "split": split,
        "map": map_name or meta.get("map") or "unknown",
        "map_in_metadata": meta.get("map"),
        "schema_version": meta.get("schema_version"),
        "started_at": meta.get("started_at"),
        "resolution": meta.get("resolution"),
        "target_fps": meta.get("target_fps"),
        "effective_fps": (report.get("video") or {}).get("effective_fps"),
        "duration_s": report.get("duration_s"),
        "session_status": meta.get("session_status"),
        "technical_status": report.get("technical_status"),
        "semantic_review": report.get("semantic_review"),
        "eligible_for_training": bool(report.get("eligible_for_training")),
        "semantic_content_digest": (report.get("semantic") or {}).get("content_digest"),
        "approved_digest": (report.get("semantic") or {}).get("approved_digest"),
        "original_session_id": original_session_id,
        "original_mp4_sha256": orig_mp4_sha,
        "has_physical_cuts": edit_manifest is not None,
        "total_frames": (report.get("frames") or {}).get("total"),
        "eligible_frames": (
            sum(len(s) for s in eligible_segments)
            if eligible_segments is not None
            else (report.get("frames") or {}).get("training_candidates")
        ),
        "continuous_segments": len(segment_meta) if segment_meta is not None else (
            len(eligible_segments) if eligible_segments is not None else None
        ),
        "segments": segment_meta or [],
        "sampled_frames": sampled_frames,
        "source_artifacts": artifacts,
    }


def check_no_cross_split_provenance_leakage(records: list[dict[str, Any]]) -> None:
    """Fail closed if any two active splits share recording origin or identical video content."""
    by_orig_sha: dict[str, tuple[str, str]] = {}
    by_orig_sid: dict[str, tuple[str, str]] = {}
    by_curr_sha: dict[str, tuple[str, str]] = {}

    for rec in records:
        split = rec["split"]
        if split not in ACTIVE_SPLITS:
            continue
        sid = rec["session_id"]
        orig_sha = rec.get("original_mp4_sha256")
        orig_sid = rec.get("original_session_id")
        curr_sha = ((rec.get("source_artifacts") or {}).get("session.mp4") or {}).get("sha256")

        for label, key, seen in (
            ("original_mp4_sha256", orig_sha, by_orig_sha),
            ("original_session_id", orig_sid, by_orig_sid),
            ("current session.mp4 sha256", curr_sha, by_curr_sha),
        ):
            if not key:
                raise ProvenanceLeakageError(f"Session '{sid}' is missing required provenance field {label}.")
            if key in seen:
                prev_split, prev_sid = seen[key]
                if prev_split != split:
                    raise ProvenanceLeakageError(
                        f"Cross-split provenance leakage detected on {label}={key!r}: "
                        f"'{prev_sid}' ({prev_split}) and '{sid}' ({split}) share origin."
                    )
            else:
                seen[key] = (split, sid)


def verify_source_sessions_against_manifest(
    manifest: dict[str, Any],
    sessions_root: Path,
    *,
    verify_full_mp4_sha256: bool = False,
) -> None:
    """Verify active sessions in `sessions_root` still match manifest provenance and eligibility.

    Designed to run fast at training/consumption startup (without re-running `ffprobe` per batch/epoch)
    while still catching eligibility revocation, edits, deletions, or corruption.
    """
    root = Path(sessions_root)
    for rec in manifest.get("sessions", []):
        if rec.get("split") not in ACTIVE_SPLITS:
            continue
        sid = rec["session_id"]
        sdir = root / sid
        if not sdir.is_dir():
            raise SnapshotStaleOrRevokedError(f"Source session '{sid}' no longer exists in {root}.")
        try:
            with guard.session_lock(sdir, read=True):
                if guard.incomplete(sdir):
                    raise SnapshotStaleOrRevokedError(
                        f"Source session '{sid}' has an incomplete curation/validation marker."
                    )
                paths = SessionPaths(sdir)
                if paths.rejection.exists():
                    raise SnapshotStaleOrRevokedError(f"Source session '{sid}' has terminal rejection marker.")
                for req in ("metadata.json", "quality_report.json", "capture_evidence.json", "session.mp4", "frames.parquet", "dataset.parquet"):
                    if not (sdir / req).is_file():
                        raise SnapshotStaleOrRevokedError(f"Source session '{sid}' is missing '{req}'.")

                meta = json.loads(paths.metadata.read_text(encoding="utf-8"))
                report = json.loads(paths.quality_report.read_text(encoding="utf-8"))
                if (
                    meta.get("eligible_for_training") is not True
                    or meta.get("rejection_reasons") != []
                    or meta.get("session_status") != "completed"
                    or meta.get("schema_version") not in CURRENT_SCHEMAS
                    or report.get("eligible_for_training") is not True
                    or report.get("technical_status") != "approved"
                    or report.get("semantic_review") != "approved"
                    or published_conflict(sdir, report)
                ):
                    raise SnapshotStaleOrRevokedError(
                        f"Source session '{sid}' is no longer officially eligible for training."
                    )

                if (report.get("semantic") or {}).get("content_digest") != rec.get("semantic_content_digest"):
                    raise SnapshotStaleOrRevokedError(
                        f"Source session '{sid}' semantic content_digest changed since snapshot creation."
                    )

                recorded_artifacts = rec.get("source_artifacts") or {}
                for name, expected in recorded_artifacts.items():
                    p = sdir / name
                    if not p.is_file():
                        raise SnapshotStaleOrRevokedError(f"Source session '{sid}' lost artifact '{name}'.")
                    st = p.stat()
                    if st.st_size != expected["bytes"]:
                        raise SnapshotStaleOrRevokedError(
                            f"Source session '{sid}' artifact '{name}' size changed ({st.st_size} != {expected['bytes']})."
                        )
                    # Hash all lightweight artifacts always; hash large session.mp4 when requested.
                    if name != "session.mp4" or verify_full_mp4_sha256:
                        actual = file_digest(p)
                        if actual["sha256"] != expected["sha256"]:
                            raise SnapshotStaleOrRevokedError(
                                f"Source session '{sid}' artifact '{name}' SHA-256 mismatch."
                            )
        except (OSError, guard.Busy) as exc:
            raise SnapshotStaleOrRevokedError(
                f"Source session '{sid}' is locked or unavailable during verification: {exc}"
            ) from exc
