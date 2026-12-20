#!/usr/bin/env python3
"""Generate consolidated cross-architecture comparison report (BC-01..BC-05 + BC-00 baselines)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from neuropilot.bc.evaluation.architecture_comparison import compare_bc_architectures  # noqa: E402

DEFAULT_V3_SNAPSHOT = (
    REPO_ROOT / "data" / "bc_snapshots" / "bc01_freestyle_first_v3_20hz_224x126_98a1269bd5b2"
)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare BC-01..BC-05 architectures on full and common T=8 aligned validation targets."
    )
    parser.add_argument("--snapshot-dir", type=Path, default=DEFAULT_V3_SNAPSHOT)
    parser.add_argument("--sessions-root", type=Path, default=REPO_ROOT / "data" / "sessions")
    parser.add_argument("--experiments-root", type=Path, default=REPO_ROOT / "experiments" / "behavioral_cloning")
    parser.add_argument("--models-root", type=Path, default=REPO_ROOT / "models" / "behavioral_cloning")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "experiments" / "behavioral_cloning" / "architecture_comparison",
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
        default=None,
        help="Optional path to export a Markdown copy of the consolidated report.",
    )
    args = parser.parse_args()

    payload = compare_bc_architectures(
        snapshot_dir=args.snapshot_dir,
        sessions_root=args.sessions_root,
        experiments_root=args.experiments_root,
        models_root=args.models_root,
        output_dir=args.output_dir,
        eval_split=args.split,
        allow_holdout_eval=args.allow_holdout_eval,
        export_md_path=args.export_md,
    )
    print(f"Architecture comparison saved to: {args.output_dir}")
    print(f"Available architectures: {payload['available_architectures']}")
    print(f"Pending architectures:   {payload['pending_architectures']}")
    print(f"Common aligned T=8 N:    {payload['common_aligned_n_samples']}")
    print(f"Plots generated:         {len(payload['plots'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
