#!/usr/bin/env python3
"""Run quantitative dataset comparison between BC-01 V1 and V2.1 snapshots (E05-I4.1)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from neuropilot.bc.evaluation.dataset_comparison import run_v1_vs_v2_1_dataset_comparison  # noqa: E402

DEFAULT_V1_SNAPSHOT = (
    REPO_ROOT / "data" / "bc_snapshots" / "bc01_freestyle_first_v0_20hz_224x126_a831cd6e9249"
)
DEFAULT_V2_1_SNAPSHOT = (
    REPO_ROOT / "data" / "bc_snapshots" / "bc01_freestyle_first_v2_1_20hz_224x126_accb7c5cf60f"
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare BC-01 V1 vs V2.1 training datasets and generate SVG plots.")
    parser.add_argument("--v1-snapshot", type=Path, default=DEFAULT_V1_SNAPSHOT)
    parser.add_argument("--v2-1-snapshot", type=Path, default=DEFAULT_V2_1_SNAPSHOT)
    parser.add_argument("--v2-1-config", type=Path, default=REPO_ROOT / "configs" / "bc" / "experiment_v2_1.json")
    parser.add_argument("--sessions-root", type=Path, default=REPO_ROOT / "data" / "sessions")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "experiments" / "behavioral_cloning" / "BC-01" / "v2_1_dataset_analysis",
    )
    parser.add_argument(
        "--doc-md",
        type=Path,
        default=REPO_ROOT / "docs" / "behavioral_cloning" / "bc01_v2_1_dataset_comparison.md",
    )
    args = parser.parse_args()

    payload = run_v1_vs_v2_1_dataset_comparison(
        v1_snapshot_dir=args.v1_snapshot,
        v2_1_snapshot_dir=args.v2_1_snapshot,
        v2_1_config_path=args.v2_1_config,
        sessions_root=args.sessions_root,
        output_dir=args.output_dir,
        doc_md_path=args.doc_md,
    )
    print(f"V1 Train samples:   {payload['train_v1']['n_samples']} ({payload['train_v1']['effective_duration_s']} s)")
    print(f"V2.1 Train samples: {payload['train_v2_1']['n_samples']} ({payload['train_v2_1']['effective_duration_s']} s)")
    print(f"Plots generated:    {', '.join(payload['plots'])}")
    print(f"Report written:     {args.doc_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
