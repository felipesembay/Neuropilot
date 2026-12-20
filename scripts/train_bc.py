#!/usr/bin/env python3
"""Train or resume a Behavioral Cloning neural network (BC-01 CompactCNN, E05-I4)."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from neuropilot.bc.evaluation.bc01_eval import evaluate_checkpoint  # noqa: E402
from neuropilot.bc.evaluation.plots import plot_learning_curves, plot_loss_by_axis  # noqa: E402
from neuropilot.bc.training.config import BCTrainingConfig, load_training_config  # noqa: E402
from neuropilot.bc.training.trainer import train_bc_model  # noqa: E402


def _resolve_repo_path(p: str | Path) -> str:
    path = Path(p)
    if path.is_absolute():
        return str(path)
    return str((REPO_ROOT / path).resolve())


def main() -> int:
    parser = argparse.ArgumentParser(description="Train or resume BC-01 CompactCNN on a verified snapshot.")
    parser.add_argument(
        "--config",
        type=Path,
        default=REPO_ROOT / "configs" / "bc" / "bc01_v1_full_seed42.json",
        help="Path to JSON training config.",
    )
    parser.add_argument("--run-id", type=str, default=None, help="Unique run identifier (never overwrites existing).")
    parser.add_argument("--resume", type=Path, default=None, help="Resume training from an existing last.pt checkpoint.")
    parser.add_argument("--seed", type=int, default=None, help="Override random seed.")
    parser.add_argument("--epochs", type=int, default=None, help="Override max epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Override batch size.")
    parser.add_argument("--grad-accum-steps", type=int, default=None, help="Override gradient accumulation steps.")
    parser.add_argument("--num-workers", type=int, default=None, help="Override DataLoader num_workers.")
    parser.add_argument("--device", type=str, choices=("cuda", "cpu", "auto"), default=None, help="Override device.")
    parser.add_argument("--no-amp", action="store_true", help="Disable AMP FP16.")
    parser.add_argument(
        "--overfit-subset",
        type=int,
        default=None,
        help="Run a train-only overfit sanity check on N training samples (never accesses val/test/ood).",
    )
    parser.add_argument(
        "--skip-final-eval",
        action="store_true",
        help="Skip automatic post-training validation evaluation of best.pt.",
    )
    parser.add_argument(
        "--no-ansi",
        action="store_true",
        help="Disable ANSI live terminal redraws (plain line-by-line output).",
    )
    args = parser.parse_args()

    cfg: BCTrainingConfig = load_training_config(args.config)
    overrides: dict = {
        "snapshot_dir": _resolve_repo_path(cfg.snapshot_dir),
        "sessions_root": _resolve_repo_path(cfg.sessions_root),
        "models_root": _resolve_repo_path(cfg.models_root),
        "experiments_root": _resolve_repo_path(cfg.experiments_root),
    }
    if args.seed is not None:
        overrides["seed"] = args.seed
    if args.epochs is not None:
        overrides["epochs"] = args.epochs
    if args.batch_size is not None:
        overrides["batch_size"] = args.batch_size
    if args.grad_accum_steps is not None:
        overrides["grad_accum_steps"] = args.grad_accum_steps
    if args.num_workers is not None:
        overrides["num_workers"] = args.num_workers
    if args.device is not None:
        overrides["device"] = args.device
    if args.no_amp:
        overrides["amp"] = False
    if args.overfit_subset is not None:
        overrides["overfit_subset_size"] = args.overfit_subset
    cfg = replace(cfg, **overrides)

    result = train_bc_model(
        cfg,
        run_id=args.run_id,
        resume_from=args.resume,
        enable_ansi=not args.no_ansi,
    )

    # Always render learning curves for completed/interrupted runs with history
    if result.history:
        plots_dir = result.experiment_dir / "plots"
        plots_dir.mkdir(parents=True, exist_ok=True)
        plot_learning_curves(
            result.history,
            plots_dir / "learning_curves.svg",
            title=f"{cfg.experiment_id} {cfg.model.architecture} Learning Curves ({result.run_id})",
        )
        plot_loss_by_axis(
            result.history,
            plots_dir / "loss_by_axis.svg",
            title=f"{cfg.experiment_id} {cfg.model.architecture} Loss por Eixo ({result.run_id})",
        )

    # Automatically run full validation evaluation on best.pt for completed non-overfit runs
    if (
        result.status == "completed"
        and cfg.overfit_subset_size is None
        and not args.skip_final_eval
        and result.best_checkpoint_path is not None
        and result.best_checkpoint_path.is_file()
    ):
        print(f"\n[EVAL] Running full validation evaluation on {result.best_checkpoint_path} ...")
        ev = evaluate_checkpoint(
            result.best_checkpoint_path,
            snapshot_dir=Path(cfg.snapshot_dir),
            sessions_root=Path(cfg.sessions_root),
            output_dir=result.experiment_dir,
            eval_split="val",
            device_str=cfg.device,
            batch_size=cfg.batch_size,
            num_workers=0,
            save_worst_frames=True,
        )
        primary_key = ev.get("primary_model_key", cfg.experiment_id)
        mc = ev["full_split"][primary_key]["macro"]
        print(
            f"[EVAL] Done — Val Macro MAE={mc['macro_mae']:.4f} | "
            f"RMSE={mc['macro_rmse']:.4f} | Active-MAE={mc['macro_active_mae']:.4f}"
        )
        print(f"[EVAL] Report: {result.experiment_dir / 'report.md'}")

    print(f"\n[DONE] Run ID: {result.run_id} | Status: {result.status} | Promotable: {result.promotable}")
    print(f"       Models:      {result.model_dir}")
    print(f"       Experiments: {result.experiment_dir}")
    return 0 if result.status in ("completed", "interrupted") else 1


if __name__ == "__main__":
    raise SystemExit(main())
