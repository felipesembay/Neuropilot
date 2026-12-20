#!/usr/bin/env python3
"""Compare BC-01 V1 vs BC-01 V2.1 runs (all seeds) + BC-00 baselines and generate decision report."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from neuropilot.bc.evaluation.compare_versions import compare_v1_vs_v2_1  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compare BC-01 V1 vs V2.1 (3 seeds each) against BC-00 baselines and export decision report."
    )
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
        default=REPO_ROOT / "experiments" / "behavioral_cloning" / "BC-01" / "comparison_v1_vs_v2_1",
    )
    parser.add_argument("--v1-regime", type=str, default="full_train")
    parser.add_argument("--v2-regime", type=str, default="v2_1_full_train")
    parser.add_argument(
        "--dataset-comparison-json",
        type=Path,
        default=REPO_ROOT / "experiments" / "behavioral_cloning" / "BC-01" / "v2_1_dataset_analysis" / "dataset_comparison_v1_vs_v2_1.json",
    )
    parser.add_argument(
        "--benchmark-json",
        type=Path,
        default=REPO_ROOT / "experiments" / "behavioral_cloning" / "BC-01" / "inference_benchmark_v2_1.json",
    )
    parser.add_argument(
        "--export-md",
        type=Path,
        default=None,
        help="Optional extra path to export the Markdown report (e.g., docs/behavioral_cloning/bc01_v2_1_results.md).",
    )
    args = parser.parse_args()

    res = compare_v1_vs_v2_1(
        experiments_bc01_dir=args.experiments_dir,
        models_bc01_dir=args.models_dir,
        output_dir=args.output_dir,
        v1_regime=args.v1_regime,
        v2_regime=args.v2_regime,
        dataset_comparison_json=args.dataset_comparison_json,
        benchmark_json=args.benchmark_json,
        export_md_path=args.export_md,
    )
    print(f"V1 valid seeds:   {res['v1_runs_count']}")
    print(f"V2.1 valid seeds: {res['v2_runs_count']}")
    print(f"Plots generated:  {', '.join(res['plots']) if res['plots'] else 'none (awaiting V2.1 runs)'}")
    print(f"Markdown report:  {res['report_md_path']}")
    print(f"Plain TXT report: {res['report_txt_path']}")
    if args.export_md is not None:
        print(f"Exported copy:    {args.export_md.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
