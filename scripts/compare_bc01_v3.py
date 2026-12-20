#!/usr/bin/env python3
"""Compare BC-01 V1 vs V2.1 vs V3 across all seeds, baselines, and optional complementary validations (E05-I4.2)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from neuropilot.bc.evaluation.compare_v1_v2_1_v3 import compare_v1_v2_1_v3  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare BC-01 V1, V2.1, and V3 runs + baselines.")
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
        default=REPO_ROOT / "experiments" / "behavioral_cloning" / "BC-01" / "comparison_v1_v2_1_v3",
    )
    parser.add_argument(
        "--dataset-comparison-json",
        type=Path,
        default=REPO_ROOT / "experiments" / "behavioral_cloning" / "BC-01" / "v3_dataset_analysis" / "dataset_comparison_v1_v2_1_v3.json",
    )
    parser.add_argument(
        "--complementary-json",
        type=Path,
        default=REPO_ROOT / "experiments" / "behavioral_cloning" / "BC-01" / "comparison_v1_v2_1_v3" / "complementary_val" / "complementary_validation_results.json",
    )
    parser.add_argument(
        "--benchmark-json",
        type=Path,
        default=REPO_ROOT / "experiments" / "behavioral_cloning" / "BC-01" / "inference_benchmark_v3.json",
    )
    parser.add_argument(
        "--export-md",
        type=Path,
        default=REPO_ROOT / "docs" / "behavioral_cloning" / "bc01_v3_results.md",
    )
    args = parser.parse_args()

    res = compare_v1_v2_1_v3(
        experiments_bc01_dir=args.experiments_dir,
        models_bc01_dir=args.models_dir,
        output_dir=args.output_dir,
        dataset_comparison_json=args.dataset_comparison_json,
        complementary_json=args.complementary_json,
        benchmark_json=args.benchmark_json,
        export_md_path=args.export_md,
    )
    print(f"Valid seeds — V1: {res['runs_count']['V1']} | V2.1: {res['runs_count']['V2.1']} | V3: {res['runs_count']['V3']}")
    print(f"Plots generated: {', '.join(res['plots']) if res['plots'] else 'none'}")
    print(f"Markdown report: {res['report_md_path']}")
    print(f"Plain TXT:       {res['report_txt_path']}")
    if args.export_md is not None:
        print(f"Exported doc:    {args.export_md.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
