#!/usr/bin/env python3
"""NeuroPilot CLI for E06-I1 (Real-Time Inference) & E06-I2 (Shadow Mode).

STRICT SAFETY INVARIANT:
Shadow Mode NEVER sends predictions to the simulator and NEVER creates virtual devices.

Subcommands:
  list-models      List verified official BC checkpoints with offline metrics.
  validate-model   Validate integrity, inference contract, RGB normalization, and physical bounds.
  benchmark        Run controlled batch-size-1 inference benchmark (FP32 + optional FP16 equivalence).
  run              Run a live Shadow Mode observation session on X11 + physical controller.
  report           Inspect quality_report.json of a recorded Shadow Mode session.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import time

import numpy as np

from neuropilot.pilot.config import DEFAULT_PILOT_CONFIG, REPO_ROOT, load_shadow_config
from neuropilot.pilot.contracts import SHADOW_MODE_BANNER
from neuropilot.pilot.inference import RealTimeInferenceEngine, compare_fp32_vs_fp16_equivalence
from neuropilot.pilot.model_loader import discover_checkpoints, load_validated_model
from neuropilot.pilot.session import (
    default_shadow_session_id,
    discover_shadow_sessions,
    load_shadow_session_detail,
)
from neuropilot.pilot.shadow import ShadowModeRunner
from neuropilot.recorder.config import WindowRegion
from neuropilot.recorder.window import resolve_region


def _parse_region(text: str) -> WindowRegion:
    parts = [int(p.strip()) for p in text.split(",")]
    if len(parts) != 4:
        raise ValueError("Region must be 'x,y,width,height'.")
    display = os.environ.get("DISPLAY") or ":0"
    return WindowRegion(parts[0], parts[1], parts[2], parts[3], display=display)


def cmd_list_models(args: argparse.Namespace) -> int:
    cfg = load_shadow_config(args.config)
    descs = discover_checkpoints(
        models_root=cfg.resolve_path(cfg.models_root),
        experiments_root=cfg.resolve_path(cfg.experiments_root),
    )
    if args.json:
        print(json.dumps([d.to_dict() for d in descs], indent=2, ensure_ascii=False))
        return 0
    print(f"=== {SHADOW_MODE_BANNER} ===")
    print(f"Verified checkpoints found: {len(descs)}\n")
    print(f"{'Tier':<12} {'Checkpoint ID':<28} {'Arch':<24} {'Res':<9} {'Hz':<4} {'T':<3} {'Test MAE':<10} {'Evt F1':<8}")
    print("-" * 106)
    for d in descs:
        e05 = (d.offline_metrics.get("e05_i7_test") or {})
        mae = f"{e05['macro_mae']:.4f}" if isinstance(e05.get("macro_mae"), (int, float)) else "n/a"
        ef1 = f"{e05['macro_event_f1']:.4f}" if isinstance(e05.get("macro_event_f1"), (int, float)) else "n/a"
        print(
            f"{d.priority_tier:<12} {d.checkpoint_id:<28} {d.architecture:<24} "
            f"{d.input_width}x{d.input_height:<5} {d.target_hz:<4} {d.sequence_length:<3} {mae:<10} {ef1:<8}"
        )
    return 0


def cmd_validate_model(args: argparse.Namespace) -> int:
    cfg = load_shadow_config(args.config)
    loaded = load_validated_model(
        args.model,
        device=args.device or cfg.device,
        models_root=cfg.resolve_path(cfg.models_root),
        experiments_root=cfg.resolve_path(cfg.experiments_root),
    )
    try:
        eng = RealTimeInferenceEngine(loaded, precision=args.precision or cfg.precision)
        warmup_ms = eng.warmup(5)
        frame = np.full((loaded.descriptor.input_height, loaded.descriptor.input_width, 3), 127, dtype=np.uint8)
        out = None
        for i in range(loaded.descriptor.sequence_length):
            out = eng.predict_frame(frame, capture_ns=1_000_000_000 + i * 50_000_000)
        assert out is not None and out.valid and out.command is not None
        payload = {
            "status": "VALID",
            "banner": SHADOW_MODE_BANNER,
            "checkpoint_id": loaded.descriptor.checkpoint_id,
            "label": loaded.descriptor.label,
            "architecture": loaded.descriptor.architecture,
            "checkpoint_sha256": loaded.descriptor.checkpoint_sha256,
            "device": str(loaded.device),
            "precision": eng.precision,
            "warmup_ms": warmup_ms,
            "inference_contract": loaded.contract,
            "normalization": loaded.descriptor.normalization,
            "smoke_output_physical": out.command.to_dict(),
            "smoke_latency_ms": round(out.total_ms, 3),
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0
    finally:
        loaded.unload()


def cmd_benchmark(args: argparse.Namespace) -> int:
    cfg = load_shadow_config(args.config)
    loaded = load_validated_model(
        args.model,
        device=args.device or cfg.device,
        models_root=cfg.resolve_path(cfg.models_root),
        experiments_root=cfg.resolve_path(cfg.experiments_root),
    )
    try:
        rng = np.random.default_rng(42)
        h, w = loaded.descriptor.input_height, loaded.descriptor.input_width
        frames = [rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8) for _ in range(args.iterations)]
        eng = RealTimeInferenceEngine(loaded, precision=args.precision or cfg.precision)
        summary = eng.benchmark(frames, warmup_iters=args.warmup)
        result = {
            "banner": SHADOW_MODE_BANNER,
            "benchmark": summary.to_dict(),
        }
        if args.compare_fp16 and loaded.device.type == "cuda":
            result["fp32_vs_fp16_amp"] = compare_fp32_vs_fp16_equivalence(loaded, frames[: min(64, len(frames))])
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    finally:
        loaded.unload()


def cmd_run(args: argparse.Namespace) -> int:
    cfg = load_shadow_config(args.config)
    if args.precision:
        cfg = cfg.__class__(**{**cfg.to_dict(), "precision": args.precision})
    if args.device:
        cfg = cfg.__class__(**{**cfg.to_dict(), "device": args.device})
    if args.no_video:
        cfg = cfg.__class__(**{**cfg.to_dict(), "record_video": False})

    explicit = _parse_region(args.region) if args.region else None
    region = resolve_region(explicit=explicit, window_title=args.window_title)

    session_id = args.name or default_shadow_session_id()
    print(f"=== {SHADOW_MODE_BANNER} ===", flush=True)
    print(
        f"Session: {session_id} | Model: {args.model} | Region: {region.width}x{region.height}+{region.x},{region.y} "
        f"| Duration: {args.duration or 'manual (Ctrl+C)'}",
        flush=True,
    )
    if args.countdown > 0:
        for sec in range(args.countdown, 0, -1):
            print(f"Starting Shadow Mode in {sec}s...", flush=True)
            time.sleep(1.0)

    runner = ShadowModeRunner(
        config=cfg,
        checkpoint_id_or_path=args.model,
        session_id=session_id,
        duration_s=args.duration,
        region=region,
        install_signal_handlers=True,
    )
    report = runner.run()
    telem = report.get("telemetry", {})
    e2e = (telem.get("latencies_ms") or {}).get("e2e_observable") or {}
    print(
        f"\nShadow Mode finished ({report['stop_reason']}): "
        f"valid_predictions={report['predictions_valid_rows']}, "
        f"eff_hz={telem.get('effective_inference_hz')}, "
        f"e2e_p95_ms={e2e.get('p95')}, "
        f"simulator_commands_sent={report['simulator_commands_sent']}",
        flush=True,
    )
    print(f"Report: {runner.session_dir / 'quality_report.json'}", flush=True)
    return 0


def cmd_report(args: argparse.Namespace) -> int:
    cfg = load_shadow_config(args.config)
    root = cfg.resolve_path(cfg.shadow_sessions_root)
    if not args.session:
        sessions = discover_shadow_sessions(root)
        print(json.dumps(sessions, indent=2, ensure_ascii=False))
        return 0
    detail = load_shadow_session_detail(root, args.session)
    if detail is None:
        print(f"Shadow session not found: {args.session}", file=sys.stderr)
        return 1
    print(json.dumps(detail, indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="NeuroPilot E06-I1/E06-I2 Shadow Mode CLI (NO AUTONOMOUS CONTROL).")
    p.add_argument("--config", type=Path, default=DEFAULT_PILOT_CONFIG, help="Path to pilot JSON config.")
    sub = p.add_subparsers(dest="command", required=True)

    p_list = sub.add_parser("list-models", help="List verified official BC checkpoints.")
    p_list.add_argument("--json", action="store_true", help="Output raw JSON.")
    p_list.set_defaults(func=cmd_list_models)

    p_val = sub.add_parser("validate-model", help="Validate checkpoint integrity and inference contract.")
    p_val.add_argument("--model", default="bc01_v5b_tanh_seed42", help="Checkpoint ID or relative path.")
    p_val.add_argument("--device", choices=["auto", "cuda", "cpu"], default=None)
    p_val.add_argument("--precision", choices=["fp32", "fp16_amp"], default=None)
    p_val.set_defaults(func=cmd_validate_model)

    p_bench = sub.add_parser("benchmark", help="Run controlled batch-size-1 inference benchmark.")
    p_bench.add_argument("--model", default="bc01_v5b_tanh_seed42", help="Checkpoint ID or relative path.")
    p_bench.add_argument("--iterations", type=int, default=200)
    p_bench.add_argument("--warmup", type=int, default=20)
    p_bench.add_argument("--device", choices=["auto", "cuda", "cpu"], default=None)
    p_bench.add_argument("--precision", choices=["fp32", "fp16_amp"], default="fp32")
    p_bench.add_argument("--compare-fp16", action="store_true", help="Measure FP32 vs FP16 AMP numerical diff.")
    p_bench.set_defaults(func=cmd_benchmark)

    p_run = sub.add_parser("run", help="Run live Shadow Mode observation session (NO actuation).")
    p_run.add_argument("--model", default="bc01_v5b_tanh_seed42", help="Checkpoint ID or relative path.")
    p_run.add_argument("--name", default=None, help="Session ID.")
    p_run.add_argument("--duration", type=float, default=60.0, help="Duration in seconds (0 = manual Ctrl+C).")
    p_run.add_argument("--countdown", type=int, default=3, help="Countdown seconds before starting.")
    p_run.add_argument("--region", default=None, help="Explicit X11 region x,y,width,height.")
    p_run.add_argument("--window-title", default=None, help="Optional X11 window title.")
    p_run.add_argument("--device", choices=["auto", "cuda", "cpu"], default=None)
    p_run.add_argument("--precision", choices=["fp32", "fp16_amp"], default=None)
    p_run.add_argument("--no-video", action="store_true", help="Disable session.mp4 recording.")
    p_run.set_defaults(func=cmd_run)

    p_rep = sub.add_parser("report", help="List Shadow Mode sessions or print a session report.")
    p_rep.add_argument("session", nargs="?", default=None, help="Optional Shadow Mode session ID.")
    p_rep.set_defaults(func=cmd_report)
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command == "run" and args.duration is not None and args.duration <= 0:
        args.duration = None
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
