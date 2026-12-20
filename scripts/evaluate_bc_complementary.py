#!/usr/bin/env python3
"""Evaluate V1, V2.1, and V3 checkpoints on independent complementary validation sessions (E05-I4.2)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from neuropilot.bc.evaluation.complementary_eval import evaluate_checkpoints_on_complementary_sessions  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Evaluate BC-01 checkpoints on complementary validation sessions using each checkpoint's own normalization."
    )
    parser.add_argument(
        "--sessions",
        nargs="+",
        default=["val_takeoff_landing_01", "val_obstacles_01"],
        help="Session IDs under --sessions-root reserved strictly for complementary validation.",
    )
    parser.add_argument("--sessions-root", type=Path, default=REPO_ROOT / "data" / "sessions")
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=REPO_ROOT / "models" / "behavioral_cloning" / "BC-01",
    )
    parser.add_argument(
        "--checkpoints",
        nargs="*",
        type=Path,
        default=None,
        help="Optional explicit checkpoint paths (defaults to all V1, V2.1, V3 full best.pt checkpoints).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "experiments" / "behavioral_cloning" / "BC-01" / "comparison_v1_v2_1_v3" / "complementary_val",
    )
    parser.add_argument("--device", type=str, choices=("cuda", "cpu", "auto"), default="auto")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    if args.checkpoints:
        ckpts = list(args.checkpoints)
    else:
        ckpts = sorted(
            [
                p
                for p in args.models_dir.glob("bc01_v*_full_seed*/best.pt")
                if p.is_file()
            ]
        )

    session_dirs = [args.sessions_root / sid for sid in args.sessions]
    res = evaluate_checkpoints_on_complementary_sessions(
        checkpoint_paths=ckpts,
        session_dirs=session_dirs,
        output_dir=args.output_dir,
        device_str=args.device,
        batch_size=args.batch_size,
    )
    print(f"Evaluated complementary sessions: {res['sessions_evaluated']}")
    if res["missing_sessions"]:
        print(f"Missing sessions (not yet recorded): {res['missing_sessions']}")
    if res["ineligible_sessions"]:
        print(f"Ineligible sessions (skipped): {res['ineligible_sessions']}")
    print(f"Output JSON: {args.output_dir / 'complementary_validation_results.json'}")
    print(f"Output MD:   {args.output_dir / 'complementary_validation_results.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
