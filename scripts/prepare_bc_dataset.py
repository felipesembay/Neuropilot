#!/usr/bin/env python3
"""Prepare or verify an immutable Behavioral Cloning training snapshot (E05-I2)."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from neuropilot.bc.config import load_config  # noqa: E402
from neuropilot.bc.snapshot import load_and_verify_snapshot, prepare_snapshot  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare or verify a safe BC training snapshot.")
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "bc" / "experiment_v0.json",
        help="Path to BC experiment JSON configuration.",
    )
    parser.add_argument("--sessions-root", type=Path, default=None, help="Override source sessions directory.")
    parser.add_argument("--snapshots-root", type=Path, default=None, help="Override snapshots output directory.")
    parser.add_argument("--snapshot-name", type=str, default=None, help="Explicit snapshot directory name.")
    parser.add_argument("--width", type=int, default=None, help="Override RGB width (16:9).")
    parser.add_argument("--height", type=int, default=None, help="Override RGB height (16:9).")
    parser.add_argument("--hz", type=int, default=None, help="Override target sampling frequency (Hz).")
    parser.add_argument("--overwrite", action="store_true", help="Atomically replace an existing snapshot.")
    parser.add_argument(
        "--verify-only",
        type=Path,
        default=None,
        help="Verify an existing snapshot directory instead of building a new one.",
    )
    parser.add_argument(
        "--verify-full-mp4-sha256",
        action="store_true",
        help="When verifying, also re-hash source session.mp4 files.",
    )
    parser.add_argument(
        "--export-manifest",
        type=Path,
        default=None,
        help="Optional path to copy snapshot_manifest.json (e.g., into an experiment folder).",
    )
    args = parser.parse_args()

    if args.verify_only is not None:
        manifest = load_and_verify_snapshot(
            args.verify_only,
            sessions_root=args.sessions_root,
            verify_source_eligibility=True,
            verify_full_mp4_sha256=args.verify_full_mp4_sha256,
        )
        print(json.dumps({
            "status": "verified_ok",
            "snapshot_id": manifest["snapshot_id"],
            "manifest_digest": manifest["manifest_digest"],
            "total_snapshot_mib": round(manifest["total_snapshot_bytes"] / (1024**2), 2),
        }, indent=2))
        return 0

    cfg = load_config(args.config)
    if args.width is not None or args.height is not None:
        cfg = replace(
            cfg,
            preprocessing=replace(
                cfg.preprocessing,
                width=args.width or cfg.preprocessing.width,
                height=args.height or cfg.preprocessing.height,
            ),
        )
    if args.hz is not None:
        cfg = replace(cfg, sampling=replace(cfg.sampling, target_hz=args.hz))

    snapshot_dir = prepare_snapshot(
        cfg,
        sessions_root=args.sessions_root,
        snapshots_root=args.snapshots_root,
        snapshot_name=args.snapshot_name,
        overwrite=args.overwrite,
    )
    manifest = load_and_verify_snapshot(
        snapshot_dir,
        sessions_root=args.sessions_root or Path(cfg.sessions_root),
        verify_source_eligibility=True,
    )
    if args.export_manifest is not None:
        args.export_manifest.parent.mkdir(parents=True, exist_ok=True)
        args.export_manifest.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )

    summary = {
        "status": "prepared_and_verified",
        "snapshot_dir": str(snapshot_dir),
        "snapshot_id": manifest["snapshot_id"],
        "manifest_digest": manifest["manifest_digest"],
        "resolution": f"{cfg.preprocessing.width}x{cfg.preprocessing.height}",
        "target_hz": cfg.sampling.target_hz,
        "total_snapshot_mib": round(manifest["total_snapshot_bytes"] / (1024**2), 2),
        "normalization_train_only": manifest["normalization"],
        "preparation_timings": manifest["preparation_timings"],
        "effective_samples_by_split": manifest["effective_samples_by_split"],
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
