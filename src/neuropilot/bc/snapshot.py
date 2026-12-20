"""Safe, immutable Behavioral Cloning training snapshot built on official E03/E04 contracts.

Design guarantees:
- Calls official `eligible_frame_snapshot()` (full `validate_session()` + `LOCK_SH` + `guard.snapshot()`)
  once per active session at snapshot preparation time; never modifies `validator.py`.
- Respects `edit_manifest.json` segment boundaries identically to `iter_eligible_segments()`.
- Decodes frames in a single sequential FFmpeg RGB24 pass per session while holding `LOCK_SH`,
  verifying exact decoded frame count == `frames.parquet` row count and zero concurrent changes.
- Publishes atomically from staging; cleans up subprocesses, locks, and staging on any exception.
- At consumption time, verifies SHA-256 of every snapshot artifact and verifies source session
  eligibility/digests without re-running `ffprobe` on every batch or epoch.
"""

from __future__ import annotations

from contextlib import contextmanager
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from neuropilot.bc.config import (
    ACTIVE_SPLITS,
    BCExperimentConfig,
    TARGET_ORDER,
    TARGET_RANGES,
)
from neuropilot.bc.manifest import (
    MANIFEST_SCHEMA_VERSION,
    ManifestError,
    SnapshotStaleOrRevokedError,
    canonical_json_sha256,
    check_no_cross_split_provenance_leakage,
    read_session_provenance,
    verify_source_sessions_against_manifest,
)
from neuropilot.bc.sampling import count_effective_samples, select_segment_frame_indices
from neuropilot.bc.transforms import RGBNormalizer, compute_rgb_stats_from_arrays
from neuropilot.recorder import segments as seg
from neuropilot.recorder import session_guard as guard
from neuropilot.recorder.config import SessionPaths
from neuropilot.recorder.validator import (
    ValidationError,
    eligible_frame_snapshot,
    file_digest,
)

INDEX_SCHEMA = pa.schema([
    ("sample_idx", pa.int64()),
    ("split", pa.string()),
    ("session_id", pa.string()),
    ("map", pa.string()),
    ("segment_id", pa.int32()),
    ("frame_id", pa.int64()),
    ("local_frame_idx", pa.int64()),
    ("capture_ns", pa.int64()),
    ("pts_ns", pa.int64()),
    ("delta_ns", pa.int64()),
    ("throttle", pa.float32()),
    ("yaw", pa.float32()),
    ("pitch", pa.float32()),
    ("roll", pa.float32()),
])


class SnapshotError(RuntimeError):
    """Base error for BC training snapshots."""


class SnapshotIntegrityError(SnapshotError):
    """Snapshot manifest or cached frame/index files failed SHA-256 verification."""


def decode_selected_frames_rgb24(
    video_path: Path,
    selected_frame_ids: list[int],
    *,
    expected_total_frames: int,
    width: int,
    height: int,
) -> np.ndarray:
    """Decode `video_path` sequentially via FFmpeg into RGB24 uint8 `[K, H, W, 3]` for exact `selected_frame_ids`.

    Strict guarantees:
    - Exact 1-to-1 correspondence with decoded frame index `0..expected_total_frames-1`.
    - Pure RGB24 pixel order (never BGR).
    - Guaranteed subprocess termination and pipe closure on exceptions.
    """
    if not selected_frame_ids:
        return np.empty((0, height, width, 3), dtype=np.uint8)
    for i in range(1, len(selected_frame_ids)):
        if selected_frame_ids[i] <= selected_frame_ids[i - 1]:
            raise SnapshotError("selected_frame_ids must be strictly increasing.")
    if selected_frame_ids[0] < 0 or selected_frame_ids[-1] >= expected_total_frames:
        raise SnapshotError(
            f"selected_frame_ids out of bounds [0, {expected_total_frames}): "
            f"[{selected_frame_ids[0]}, {selected_frame_ids[-1]}]"
        )

    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-threads",
        "0",
        "-i",
        str(video_path),
        "-vf",
        f"scale={width}:{height}:flags=bilinear",
        "-fps_mode",
        "passthrough",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    ]
    frame_bytes = width * height * 3
    out = np.empty((len(selected_frame_ids), height, width, 3), dtype=np.uint8)

    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )
    decoded_count = 0
    keep_ptr = 0
    target_n = len(selected_frame_ids)
    try:
        assert proc.stdout is not None
        while True:
            buf = proc.stdout.read(frame_bytes)
            if not buf:
                break
            if len(buf) != frame_bytes:
                raise SnapshotError(
                    f"Truncated RGB frame {decoded_count} from {video_path.name}: "
                    f"got {len(buf)} bytes, expected {frame_bytes}."
                )
            if keep_ptr < target_n and decoded_count == selected_frame_ids[keep_ptr]:
                out[keep_ptr] = np.frombuffer(buf, dtype=np.uint8).reshape((height, width, 3))
                keep_ptr += 1
            decoded_count += 1
        stderr_text = proc.stderr.read().decode(errors="replace").strip() if proc.stderr else ""
        rc = proc.wait(timeout=30)
    except BaseException:
        try:
            proc.kill()
        except OSError:
            pass
        try:
            proc.wait(timeout=5)
        except Exception:
            pass
        raise
    finally:
        for pipe in (proc.stdout, proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError:
                    pass

    if rc != 0:
        raise SnapshotError(f"FFmpeg decode failed (rc={rc}) for {video_path}: {stderr_text[:300]}")
    if decoded_count != expected_total_frames:
        raise SnapshotError(
            f"Decoded frame count mismatch for {video_path.name}: "
            f"decoded={decoded_count} != expected={expected_total_frames}."
        )
    if keep_ptr != target_n:
        raise SnapshotError(
            f"Did not collect all selected frames from {video_path.name}: got {keep_ptr}/{target_n}."
        )
    return out


def _group_contiguous_segments(frame_ids: list[int], boundaries: frozenset[int]) -> list[list[int]]:
    """Identical grouping contract to `validator.iter_eligible_segments`."""
    segments: list[list[int]] = []
    run: list[int] = []
    for fid in frame_ids:
        if run and (fid != run[-1] + 1 or fid in boundaries):
            segments.append(run)
            run = []
        run.append(fid)
    if run:
        segments.append(run)
    return segments


def _validate_target_ranges(throttle: float, yaw: float, pitch: float, roll: float, sid: str, fid: int) -> None:
    vals = {"throttle": throttle, "yaw": yaw, "pitch": pitch, "roll": roll}
    for name in TARGET_ORDER:
        lo, hi = TARGET_RANGES[name]
        v = vals[name]
        if not np.isfinite(v) or not (lo <= v <= hi):
            raise SnapshotError(
                f"Target out of contract range in {sid} frame {fid}: {name}={v!r} not in [{lo}, {hi}]."
            )


def _fsync_dir(directory: Path) -> None:
    fd = os.open(directory, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def prepare_snapshot(
    config: BCExperimentConfig,
    *,
    sessions_root: Path | None = None,
    snapshots_root: Path | None = None,
    snapshot_name: str | None = None,
    overwrite: bool = False,
) -> Path:
    """Validate all configured active sessions and atomically build an immutable BC training snapshot."""
    t_total_start = time.monotonic()
    s_root = Path(sessions_root or config.sessions_root).resolve()
    out_root = Path(snapshots_root or config.snapshots_root).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    staging_root = out_root / ".staging"
    staging_root.mkdir(parents=True, exist_ok=True)
    staging_dir = staging_root / f"{config.experiment_name}_{os.getpid()}_{time.time_ns()}"
    staging_dir.mkdir(parents=True, exist_ok=False)

    manifest_sessions: list[dict[str, Any]] = []
    index_rows: list[dict[str, Any]] = []
    snapshot_artifacts: dict[str, dict[str, Any]] = {}
    train_arrays_paths: list[Path] = []
    split_full_seg_timestamps: dict[str, list[list[int]]] = {sp: [] for sp in ACTIVE_SPLITS}
    timings: dict[str, Any] = {
        "validation_s": 0.0,
        "decode_s": 0.0,
        "normalization_s": 0.0,
        "hashing_s": 0.0,
        "per_session": {},
    }

    try:
        # 1. Process every active session under official `eligible_frame_snapshot()` lock + full validation.
        for split_name, sid in config.splits.active_pairs():
            sdir = s_root / sid
            if not sdir.is_dir():
                raise SnapshotError(f"Configured session '{sid}' ({split_name}) not found in {s_root}.")
            paths = SessionPaths(sdir)
            t_val0 = time.monotonic()

            with eligible_frame_snapshot(sdir) as frames_fn:
                t_val_elapsed = time.monotonic() - t_val0
                timings["validation_s"] += t_val_elapsed
                pre_snap = guard.snapshot(sdir)

                eligible_ids = list(frames_fn())
                boundaries = seg.starts(paths)
                eligible_segments = _group_contiguous_segments(eligible_ids, boundaries)
                if not eligible_segments:
                    raise SnapshotError(f"Session '{sid}' yielded zero eligible continuous segments.")

                # Load official synced tables while LOCK_SH is still held.
                ftable = pq.read_table(
                    paths.frames,
                    columns=["frame_id", "capture_ns", "pts_ns", "valid"],
                )
                dtable = pq.read_table(
                    paths.dataset,
                    columns=["frame_id", "capture_ns", "delta_ns", "throttle", "yaw", "pitch", "roll", "valid"],
                )
                total_frames = ftable.num_rows
                f_cap = ftable["capture_ns"].to_pylist()
                f_pts = ftable["pts_ns"].to_pylist()
                d_cap = dtable["capture_ns"].to_pylist()
                d_delta = dtable["delta_ns"].to_pylist()
                d_valid = dtable["valid"].to_pylist()
                d_thr = dtable["throttle"].to_pylist()
                d_yaw = dtable["yaw"].to_pylist()
                d_pit = dtable["pitch"].to_pylist()
                d_rol = dtable["roll"].to_pylist()

                selected_fids: list[int] = []
                selected_meta: list[tuple[int, int]] = []  # (segment_id, frame_id)
                segment_records: list[dict[str, Any]] = []

                for seg_idx, seg_fids in enumerate(eligible_segments):
                    seg_caps = [int(f_cap[fid]) for fid in seg_fids]
                    split_full_seg_timestamps[split_name].append(seg_caps)
                    local_kept = select_segment_frame_indices(
                        seg_caps,
                        config.sampling.target_hz,
                        selection_rule=config.sampling.selection_rule,
                    )
                    kept_fids = [seg_fids[i] for i in local_kept]
                    segment_records.append({
                        "segment_id": seg_idx,
                        "first_frame_id": seg_fids[0],
                        "last_frame_id": seg_fids[-1],
                        "eligible_count": len(seg_fids),
                        "sampled_count": len(kept_fids),
                        "start_ns": seg_caps[0],
                        "end_ns": seg_caps[-1],
                    })
                    for fid in kept_fids:
                        if not d_valid[fid] or d_cap[fid] != f_cap[fid] or d_delta[fid] is None or d_delta[fid] > 0:
                            raise SnapshotError(
                                f"Causal/validity contract violation in '{sid}' frame {fid}."
                            )
                        _validate_target_ranges(
                            float(d_thr[fid]), float(d_yaw[fid]), float(d_pit[fid]), float(d_rol[fid]), sid, fid
                        )
                        selected_fids.append(fid)
                        selected_meta.append((seg_idx, fid))

                # Decode exact selected RGB24 frames sequentially while LOCK_SH is still held.
                t_dec0 = time.monotonic()
                frames_arr = decode_selected_frames_rgb24(
                    paths.video,
                    selected_fids,
                    expected_total_frames=total_frames,
                    width=config.preprocessing.width,
                    height=config.preprocessing.height,
                )
                t_dec_elapsed = time.monotonic() - t_dec0
                timings["decode_s"] += t_dec_elapsed

                # Verify zero concurrent modification occurred during decoding.
                if guard.snapshot(sdir) != pre_snap:
                    raise SnapshotError(f"Concurrent modification detected in session '{sid}' during snapshot build.")

                # Record cryptographic provenance while LOCK_SH is still held.
                prov = read_session_provenance(
                    sdir,
                    split=split_name,
                    map_name=config.session_maps.get(sid),
                    eligible_segments=eligible_segments,
                    segment_meta=segment_records,
                    sampled_frames=len(selected_fids),
                )

            # Persist session frames array in staging dir.
            arr_name = f"frames_{sid}.npy"
            arr_path = staging_dir / arr_name
            np.save(arr_path, frames_arr, allow_pickle=False)
            del frames_arr

            t_h0 = time.monotonic()
            snapshot_artifacts[arr_name] = file_digest(arr_path)
            timings["hashing_s"] += time.monotonic() - t_h0

            if split_name == "train":
                train_arrays_paths.append(arr_path)

            prov["snapshot_frame_file"] = arr_name
            manifest_sessions.append(prov)
            timings["per_session"][sid] = {
                "split": split_name,
                "validation_s": round(t_val_elapsed, 3),
                "decode_s": round(t_dec_elapsed, 3),
                "sampled_frames": len(selected_fids),
            }

            map_label = prov["map"]
            for local_idx, (seg_idx, fid) in enumerate(selected_meta):
                index_rows.append({
                    "sample_idx": len(index_rows),
                    "split": split_name,
                    "session_id": sid,
                    "map": map_label,
                    "segment_id": seg_idx,
                    "frame_id": fid,
                    "local_frame_idx": local_idx,
                    "capture_ns": int(f_cap[fid]),
                    "pts_ns": int(f_pts[fid]),
                    "delta_ns": int(d_delta[fid]),
                    "throttle": np.float32(d_thr[fid]),
                    "yaw": np.float32(d_yaw[fid]),
                    "pitch": np.float32(d_pit[fid]),
                    "roll": np.float32(d_rol[fid]),
                })

        # 2. Record explicitly excluded sessions (provenance only — NEVER decoded or indexed).
        for sid in config.splits.excluded:
            sdir = s_root / sid
            if sdir.is_dir():
                prov = read_session_provenance(
                    sdir,
                    split="excluded",
                    map_name=config.session_maps.get(sid),
                    sampled_frames=0,
                )
                prov["exclusion_reason"] = "excluded_in_experiment_manifest"
                manifest_sessions.append(prov)

        # 3. Enforce cross-split provenance independence (zero shared recording origin across splits).
        check_no_cross_split_provenance_leakage(manifest_sessions)

        # 4. Compute RGB channel normalization strictly on TRAIN split frames.
        t_norm0 = time.monotonic()
        train_mmaps = [np.load(p, mmap_mode="r") for p in train_arrays_paths]
        normalizer: RGBNormalizer = compute_rgb_stats_from_arrays(train_mmaps)
        del train_mmaps
        timings["normalization_s"] = round(time.monotonic() - t_norm0, 3)

        # 5. Write index.parquet.
        index_path = staging_dir / "index.parquet"
        table = pa.Table.from_pylist(index_rows, schema=INDEX_SCHEMA)
        pq.write_table(table, index_path)
        t_h0 = time.monotonic()
        snapshot_artifacts["index.parquet"] = file_digest(index_path)
        timings["hashing_s"] += time.monotonic() - t_h0

        # 6. Compute effective sample table across all supported Hz and T values.
        effective_samples = {
            sp: count_effective_samples(
                split_full_seg_timestamps[sp],
                selection_rule=config.sampling.selection_rule,
            )
            for sp in ACTIVE_SPLITS
        }

        timings["validation_s"] = round(timings["validation_s"], 3)
        timings["decode_s"] = round(timings["decode_s"], 3)
        timings["hashing_s"] = round(timings["hashing_s"], 3)
        timings["total_s"] = round(time.monotonic() - t_total_start, 3)

        # Deterministic snapshot identity derived from config + verified provenance + artifacts.
        identity_basis = {
            "config": config.to_dict(),
            "active_provenance": [
                {
                    "session_id": s["session_id"],
                    "split": s["split"],
                    "original_mp4_sha256": s["original_mp4_sha256"],
                    "semantic_content_digest": s["semantic_content_digest"],
                }
                for s in manifest_sessions
                if s["split"] in ACTIVE_SPLITS
            ],
        }
        short_id = canonical_json_sha256(identity_basis)[:12]
        final_name = snapshot_name or (
            f"{config.experiment_name}_{config.sampling.target_hz}hz_"
            f"{config.preprocessing.width}x{config.preprocessing.height}_{short_id}"
        )

        manifest_body: dict[str, Any] = {
            "manifest_schema_version": MANIFEST_SCHEMA_VERSION,
            "snapshot_id": final_name,
            "content_fingerprint": short_id,
            "created_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "experiment_id": config.experiment_id,
            "experiment_name": config.experiment_name,
            "config": config.to_dict(),
            "target_order": list(TARGET_ORDER),
            "target_ranges": {k: list(v) for k, v in TARGET_RANGES.items()},
            "normalization": normalizer.to_dict(),
            "effective_samples_by_split": effective_samples,
            "sessions": manifest_sessions,
            "snapshot_artifacts": snapshot_artifacts,
            "total_snapshot_bytes": sum(v["bytes"] for v in snapshot_artifacts.values()),
            "preparation_timings": timings,
        }
        manifest_body["manifest_digest"] = canonical_json_sha256(manifest_body)

        manifest_path = staging_dir / "snapshot_manifest.json"
        manifest_path.write_text(
            json.dumps(manifest_body, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        _fsync_dir(staging_dir)

        final_dir = out_root / final_name
        if final_dir.exists():
            if not overwrite:
                raise SnapshotError(
                    f"Snapshot already exists at {final_dir}. Pass overwrite=True or a distinct snapshot_name."
                )
            backup_dir = staging_root / f".old_{final_name}_{os.getpid()}_{time.time_ns()}"
            os.rename(final_dir, backup_dir)
            try:
                os.rename(staging_dir, final_dir)
                _fsync_dir(out_root)
            except BaseException:
                os.rename(backup_dir, final_dir)
                raise
            shutil.rmtree(backup_dir, ignore_errors=True)
        else:
            os.rename(staging_dir, final_dir)
            _fsync_dir(out_root)

        return final_dir
    except BaseException:
        shutil.rmtree(staging_dir, ignore_errors=True)
        raise


def load_and_verify_snapshot(
    snapshot_dir: Path,
    *,
    sessions_root: Path | None = None,
    verify_source_eligibility: bool = True,
    verify_full_mp4_sha256: bool = False,
) -> dict[str, Any]:
    """Load `snapshot_manifest.json` and fail-closed on ANY tampering, corruption, or source revocation."""
    sdir = Path(snapshot_dir).resolve()
    manifest_path = sdir / "snapshot_manifest.json"
    if not manifest_path.is_file():
        raise SnapshotIntegrityError(f"Missing snapshot_manifest.json in {sdir}")

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except ValueError as exc:
        raise SnapshotIntegrityError(f"Malformed snapshot_manifest.json: {exc}") from exc

    if not isinstance(manifest, dict) or manifest.get("manifest_schema_version") != MANIFEST_SCHEMA_VERSION:
        raise SnapshotIntegrityError("Unsupported or malformed snapshot manifest schema.")

    recorded_digest = manifest.get("manifest_digest")
    body_without_digest = {k: v for k, v in manifest.items() if k != "manifest_digest"}
    if not recorded_digest or canonical_json_sha256(body_without_digest) != recorded_digest:
        raise SnapshotIntegrityError("snapshot_manifest.json digest mismatch (manifest was altered).")

    # Verify cross-split provenance invariant inside manifest itself.
    check_no_cross_split_provenance_leakage(manifest.get("sessions", []))

    # Verify SHA-256 of EVERY snapshot artifact (`index.parquet` and all `frames_*.npy`).
    artifacts = manifest.get("snapshot_artifacts")
    if not isinstance(artifacts, dict) or "index.parquet" not in artifacts:
        raise SnapshotIntegrityError("snapshot_artifacts missing or incomplete.")
    for name, expected in artifacts.items():
        p = sdir / name
        if not p.is_file():
            raise SnapshotIntegrityError(f"Snapshot artifact missing: {name}")
        actual = file_digest(p)
        if actual != expected:
            raise SnapshotIntegrityError(
                f"Snapshot artifact '{name}' failed SHA-256/size verification (altered or corrupted)."
            )

    # Verify index.parquet contains ZERO excluded sessions and strictly matches manifest splits.
    idx_table = pq.read_table(sdir / "index.parquet", columns=["split", "session_id"])
    allowed_by_split = {
        sp: {s["session_id"] for s in manifest["sessions"] if s["split"] == sp}
        for sp in ACTIVE_SPLITS
    }
    excluded_ids = {s["session_id"] for s in manifest["sessions"] if s["split"] == "excluded"}
    for sp, sid in zip(idx_table["split"].to_pylist(), idx_table["session_id"].to_pylist()):
        if sid in excluded_ids or sp not in allowed_by_split or sid not in allowed_by_split[sp]:
            raise SnapshotIntegrityError(
                f"Index integrity violation: unexpected ({sp}, {sid}) in index.parquet."
            )

    # Verify source sessions in `data/sessions/` still match manifest hashes & eligibility.
    if verify_source_eligibility:
        src_root = Path(sessions_root or manifest["config"]["sessions_root"]).resolve()
        verify_source_sessions_against_manifest(
            manifest,
            src_root,
            verify_full_mp4_sha256=verify_full_mp4_sha256,
        )

    return manifest


@contextmanager
def verified_snapshot_guard(
    snapshot_dir: Path,
    *,
    sessions_root: Path | None = None,
    verify_source_eligibility: bool = True,
    verify_full_mp4_sha256: bool = False,
):
    """Verify snapshot on entry and re-check snapshot stat + source eligibility during/after execution.

    Detects mid-run snapshot tampering, concurrent session curation locks, or eligibility revocation
    without re-running `ffprobe` on every batch or epoch.
    """
    sdir = Path(snapshot_dir).resolve()
    manifest = load_and_verify_snapshot(
        sdir,
        sessions_root=sessions_root,
        verify_source_eligibility=verify_source_eligibility,
        verify_full_mp4_sha256=verify_full_mp4_sha256,
    )
    initial_snap = guard.snapshot(sdir)
    src_root = Path(sessions_root or manifest["config"]["sessions_root"]).resolve()

    def check_runtime() -> None:
        if guard.snapshot(sdir) != initial_snap:
            raise SnapshotIntegrityError(
                f"Snapshot directory '{sdir.name}' changed during execution."
            )
        if verify_source_eligibility:
            verify_source_sessions_against_manifest(
                manifest,
                src_root,
                verify_full_mp4_sha256=False,
            )

    yield manifest, check_runtime
    check_runtime()


__all__ = [
    "INDEX_SCHEMA",
    "ManifestError",
    "SnapshotError",
    "SnapshotIntegrityError",
    "SnapshotStaleOrRevokedError",
    "ValidationError",
    "decode_selected_frames_rgb24",
    "load_and_verify_snapshot",
    "prepare_snapshot",
    "verified_snapshot_guard",
]
