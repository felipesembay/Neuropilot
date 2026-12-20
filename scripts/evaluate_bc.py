#!/usr/bin/env python3
"""Evaluate a trained BC checkpoint on validation (without retraining, holdouts locked)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from neuropilot.bc.config import TARGET_ORDER  # noqa: E402
from neuropilot.bc.evaluation.bc01_eval import evaluate_checkpoint  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate a BC-01 checkpoint on validation split.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Path to best.pt or last.pt checkpoint.")
    parser.add_argument("--snapshot-dir", type=Path, default=None, help="Optional override for snapshot directory.")
    parser.add_argument("--sessions-root", type=Path, default=None, help="Optional override for source sessions dir.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Optional override for experiment output dir.")
    parser.add_argument("--split", type=str, default="val", help="Split to evaluate (default: val; test/ood locked).")
    parser.add_argument(
        "--allow-holdout-eval",
        action="store_true",
        help="Explicit unlock for holdout splits (RESERVED FOR E05-I7 ONLY).",
    )
    parser.add_argument("--device", type=str, choices=("cuda", "cpu", "auto"), default="auto")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--no-worst-frames", action="store_true", help="Skip generating worst-error PNG contact sheet.")
    args = parser.parse_args()

    ev = evaluate_checkpoint(
        args.checkpoint,
        snapshot_dir=args.snapshot_dir,
        sessions_root=args.sessions_root,
        output_dir=args.output_dir,
        eval_split=args.split,
        allow_holdout_eval=args.allow_holdout_eval,
        device_str=args.device,
        batch_size=args.batch_size,
        num_workers=0,
        save_worst_frames=not args.no_worst_frames,
    )

    primary_key = ev.get("primary_model_key", ev.get("experiment_id", "BC-01"))
    arch_name = ev.get("architecture", "CompactCNN")
    seq_len = ev.get("sequence_length", 1)
    print(f"{primary_key} ({arch_name}, T={seq_len}) Evaluation completed — run_id={ev['run_id']} | split={ev['eval_split']} (N={ev['full_eval_samples']})")
    print(f"Checkpoint: {ev['checkpoint_path']} (epoch={ev['checkpoint_epoch']}, sha256={ev['checkpoint_sha256'][:16]}...)")
    print("")
    print(f"{'Axis':<10} {'MAE':>8} {'RMSE':>8} {'Bias':>8} {'R2':>8} {'Pearson':>8} {'Act-MAE':>8} {'Act-F1':>8} {'Evt-F1':>8}")
    for ax in TARGET_ORDER:
        m = ev["full_split"][primary_key]["per_axis"][ax]
        af1 = ev.get("activity_metrics", {}).get("per_axis", {}).get(ax, {}).get("active_f1")
        ef1 = ev.get("event_metrics", {}).get("per_axis", {}).get(ax, {}).get("event_f1")
        r2 = f"{m['r2']:+.4f}" if m["r2"] is not None else "N/A"
        pr = f"{m['pearson_r']:+.4f}" if m["pearson_r"] is not None else "N/A"
        am = f"{m['active_mae']:.4f}" if m["active_mae"] is not None else "N/A"
        af1_s = f"{af1:.4f}" if af1 is not None else "N/A"
        ef1_s = f"{ef1:.4f}" if ef1 is not None else "N/A"
        print(
            f"{ax:<10} {m['mae']:>8.4f} {m['rmse']:>8.4f} {m['bias']:>+8.4f} "
            f"{r2:>8} {pr:>8} {am:>8} {af1_s:>8} {ef1_s:>8}"
        )
    mc = ev["full_split"][primary_key]["macro"]
    af1_m = ev.get("activity_metrics", {}).get("macro", {}).get("macro_active_f1")
    ef1_m = ev.get("event_metrics", {}).get("macro", {}).get("macro_event_f1")
    print(
        f"{'MACRO':<10} {mc['macro_mae']:>8.4f} {mc['macro_rmse']:>8.4f} {'—':>8} {'—':>8} {'—':>8} "
        f"{mc['macro_active_mae']:>8.4f} "
        f"{(f'{af1_m:.4f}' if af1_m is not None else 'N/A'):>8} "
        f"{(f'{ef1_m:.4f}' if ef1_m is not None else 'N/A'):>8}"
    )
    print(f"\nPlots generated: {', '.join(ev['plots'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
