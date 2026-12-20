#!/usr/bin/env python3
"""Consolidate all valid BC-01 runs (seeds + ablation + benchmark) into a report for scientific review."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from neuropilot.bc.evaluation.consolidate import consolidate_bc01_runs  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Consolidate valid BC-01 runs into Markdown/TXT/JSON reports and comparison SVG plots."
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
        default=REPO_ROOT / "experiments" / "behavioral_cloning" / "BC-01" / "consolidated",
    )
    parser.add_argument(
        "--benchmark-json",
        type=Path,
        default=REPO_ROOT / "experiments" / "behavioral_cloning" / "BC-01" / "inference_benchmark.json",
    )
    parser.add_argument(
        "--runs",
        nargs="*",
        default=None,
        help="Optional explicit list of run_ids to consolidate (defaults to all valid runs).",
    )
    parser.add_argument(
        "--regime",
        type=str,
        default="full_train",
        help="Primary training regime to aggregate (e.g., full_train for V1 or v2_1_full_train for V2.1).",
    )
    parser.add_argument(
        "--export-md",
        type=Path,
        default=None,
        help="Optional extra path to export the consolidated Markdown report (e.g., docs/behavioral_cloning/bc01_results.md).",
    )
    args = parser.parse_args()

    result = consolidate_bc01_runs(
        experiments_bc01_dir=args.experiments_dir,
        models_bc01_dir=args.models_dir,
        output_dir=args.output_dir,
        benchmark_json=args.benchmark_json,
        explicit_run_ids=args.runs,
        export_md_path=args.export_md,
        primary_regime=args.regime,
    )
    print(f"Consolidated valid BC-01 runs: {result['valid_runs_count']}")
    print(f"  Full train runs: {result['full_train_runs_count']}")
    print(f"  Ablation runs:   {result['ablation_runs_count']}")
    print(f"  Skipped/invalid: {len(result['excluded_non_valid_runs'])}")
    print(f"Markdown report:   {result['report_md_path']}")
    print(f"Plain TXT report:  {result['report_txt_path']}")
    if args.export_md is not None:
        print(f"Exported copy:     {args.export_md.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
