#!/usr/bin/env python3
"""Benchmark BC inference latency and resources (batch_size=1) for all architectures (BC-01..BC-05)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from neuropilot.bc.evaluation.benchmark import (  # noqa: E402
    format_benchmark_md,
    run_inference_benchmark,
    save_benchmark_outputs,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark BC model inference latency and VRAM (batch_size=1).")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Optional trained checkpoint (.pt).",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional training config JSON (used if --checkpoint is omitted).",
    )
    parser.add_argument(
        "--architecture",
        type=str,
        default=None,
        help="Optional registered architecture name (CompactCNN, ResNet18BC, MobileNetV3SmallBC, CompactCNNGRU, CompactCNNLSTM).",
    )
    parser.add_argument("--sequence-length", type=int, default=None, help="Optional T override with --architecture.")
    parser.add_argument("--warmup", type=int, default=30, help="Warm-up iterations per mode.")
    parser.add_argument("--iterations", type=int, default=200, help="Timed iterations per mode.")
    parser.add_argument("--skip-cpu", action="store_true", help="Skip CPU FP32 benchmark.")
    parser.add_argument("--skip-gpu", action="store_true", help="Skip GPU FP32 / AMP FP16 benchmarks.")
    parser.add_argument("--no-feature-cache", action="store_true", help="Skip optional cached visual feature benchmark.")
    parser.add_argument(
        "--out-json",
        type=Path,
        default=REPO_ROOT / "experiments" / "behavioral_cloning" / "BC-01" / "inference_benchmark.json",
    )
    parser.add_argument(
        "--out-md",
        type=Path,
        default=REPO_ROOT / "experiments" / "behavioral_cloning" / "BC-01" / "inference_benchmark.md",
    )
    args = parser.parse_args()

    bench = run_inference_benchmark(
        checkpoint_path=args.checkpoint,
        config_path=args.config,
        architecture=args.architecture,
        sequence_length=args.sequence_length,
        warmup=args.warmup,
        iterations=args.iterations,
        run_cpu=not args.skip_cpu,
        run_gpu=not args.skip_gpu,
        benchmark_feature_cache=not args.no_feature_cache,
    )
    save_benchmark_outputs(bench, args.out_json, args.out_md)
    print(format_benchmark_md(bench))
    print(f"Saved JSON: {args.out_json}")
    print(f"Saved MD:   {args.out_md}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
