#!/usr/bin/env python3
"""Compare BC-01 V3 (unweighted) vs V4-A, V4-B, V4-C (weighted losses, seed 42) using v2.0 metrics."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from neuropilot.bc.evaluation.compare_bc01_v4 import compare_bc01_v3_vs_v4  # noqa: E402

DEFAULT_V3_SNAPSHOT = (
    REPO_ROOT / "data" / "bc_snapshots" / "bc01_freestyle_first_v3_20hz_224x126_98a1269bd5b2"
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare BC-01 V3 vs V4-A/B/C weighted-loss experiments on full (602) and aligned (595) val."
    )
    parser.add_argument("--snapshot-dir", type=Path, default=DEFAULT_V3_SNAPSHOT)
    parser.add_argument("--sessions-root", type=Path, default=REPO_ROOT / "data" / "sessions")
    parser.add_argument(
        "--experiments-dir",
        type=Path,
        default=REPO_ROOT / "experiments" / "behavioral_cloning" / "BC-01",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=REPO_ROOT / "models" / "behavioral_cloning" / "BC-01",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "experiments" / "behavioral_cloning" / "BC-01" / "comparison_v3_vs_v4",
    )
    parser.add_argument("--split", type=str, default="val")
    parser.add_argument(
        "--allow-holdout-eval",
        action="store_true",
        help="Explicit unlock for holdout splits (RESERVED FOR E05-I7 ONLY).",
    )
    parser.add_argument(
        "--export-md",
        type=Path,
        default=REPO_ROOT / "docs" / "behavioral_cloning" / "bc01_v4_loss_comparison_results.md",
    )
    args = parser.parse_args()

    payload = compare_bc01_v3_vs_v4(
        snapshot_dir=args.snapshot_dir,
        sessions_root=args.sessions_root,
        experiments_bc01_dir=args.experiments_dir,
        models_bc01_dir=args.models_dir,
        output_dir=args.output_dir,
        eval_split=args.split,
        allow_holdout_eval=args.allow_holdout_eval,
        export_md_path=args.export_md,
    )
    print(f"V3 vs V4 comparison saved to: {args.output_dir}")
    print(f"Available variants: {payload['available_variants']}")
    print(f"Pending variants:   {payload['pending_variants']}")
    print(f"Plots generated:    {len(payload['plots'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
