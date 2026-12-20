#!/usr/bin/env python3
"""Compare BC-01 V1, V2.1, and V3 training datasets quantitatively and generate SVG plots (E05-I4.2)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from neuropilot.bc.evaluation.dataset_comparison_v3 import run_v1_v2_1_v3_dataset_comparison  # noqa: E402


def _find_snapshot(prefix: str) -> Path:
    root = REPO_ROOT / "data" / "bc_snapshots"
    matches = sorted([p for p in root.iterdir() if p.is_dir() and p.name.startswith(prefix)])
    if not matches:
        raise FileNotFoundError(f"No snapshot found matching prefix '{prefix}' under {root}")
    return matches[-1]


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare V1, V2.1, and V3 BC datasets and generate SVG plots.")
    parser.add_argument("--v1-snapshot", type=Path, default=None)
    parser.add_argument("--v2-1-snapshot", type=Path, default=None)
    parser.add_argument("--v3-snapshot", type=Path, default=None)
    parser.add_argument("--v3-config", type=Path, default=REPO_ROOT / "configs" / "bc" / "experiment_v3.json")
    parser.add_argument("--sessions-root", type=Path, default=REPO_ROOT / "data" / "sessions")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "experiments" / "behavioral_cloning" / "BC-01" / "v3_dataset_analysis",
    )
    parser.add_argument(
        "--doc-md",
        type=Path,
        default=REPO_ROOT / "docs" / "behavioral_cloning" / "bc01_v3_dataset_comparison.md",
    )
    args = parser.parse_args()

    v1_snap = args.v1_snapshot or _find_snapshot("bc01_freestyle_first_v0_")
    v2_snap = args.v2_1_snapshot or _find_snapshot("bc01_freestyle_first_v2_1_")
    v3_snap = args.v3_snapshot or _find_snapshot("bc01_freestyle_first_v3_")

    payload = run_v1_v2_1_v3_dataset_comparison(
        v1_snapshot_dir=v1_snap,
        v2_1_snapshot_dir=v2_snap,
        v3_snapshot_dir=v3_snap,
        v3_config_path=args.v3_config,
        sessions_root=args.sessions_root,
        output_dir=args.output_dir,
        doc_md_path=args.doc_md,
    )
    for v in ("V1", "V2.1", "V3"):
        st = payload["train_by_version"][v]
        print(f"{v:<4} Train samples: {st['n_samples']:,} ({st['effective_duration_s']:.1f} s)")
    print(f"Plots generated: {', '.join(payload['plots'])}")
    print(f"Report written:  {args.doc_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
