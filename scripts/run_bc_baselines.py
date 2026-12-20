#!/usr/bin/env python3
"""Run BC-00 statistical baselines (BC-00A..BC-00D) and ablation on a verified BC snapshot (E05-I3)."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import platform
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np  # noqa: E402
import PIL  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402
import torchvision  # noqa: E402

from neuropilot.bc.config import TARGET_ORDER, load_config  # noqa: E402
from neuropilot.bc.evaluation.artifacts import (  # noqa: E402
    create_run_dir,
    flatten_metrics_for_csv,
    write_axis_csv,
    write_json,
    write_predictions_parquet,
    write_session_csv,
)
from neuropilot.bc.evaluation.baselines import (  # noqa: E402
    MeanBaseline,
    MedianBaseline,
    NeutralBaseline,
    PersistenceBaseline,
)
from neuropilot.bc.evaluation.metrics import (  # noqa: E402
    ACTIVE_THRESHOLD,
    AXIS_CENTERS,
    AXIS_SPANS,
    enforce_split_access,
    evaluate_predictions,
)
from neuropilot.bc.evaluation.plots import (  # noqa: E402
    plot_metric_comparison,
    plot_residual_distributions,
    plot_target_distributions,
    plot_temporal_comparison,
)
from neuropilot.bc.snapshot import verified_snapshot_guard  # noqa: E402

DEFAULT_SNAPSHOT = (
    REPO_ROOT / "data" / "bc_snapshots" / "bc01_freestyle_first_v0_20hz_224x126_a831cd6e9249"
)


def _load_split_table(
    snapshot_dir: Path,
    split: str,
    *,
    exclude_sessions: frozenset[str] = frozenset(),
) -> dict[str, Any]:
    """Load deterministic ordered rows for a split directly from verified snapshot index.parquet."""
    table = pq.read_table(snapshot_dir / "index.parquet")
    splits = table["split"].to_pylist()
    sids = table["session_id"].to_pylist()
    maps = table["map"].to_pylist()
    segs = table["segment_id"].to_pylist()
    fids = table["frame_id"].to_pylist()
    caps = table["capture_ns"].to_pylist()
    thrs = table["throttle"].to_pylist()
    yaws = table["yaw"].to_pylist()
    pits = table["pitch"].to_pylist()
    rols = table["roll"].to_pylist()

    rows = []
    for i, sp in enumerate(splits):
        if sp != split:
            continue
        if sids[i] in exclude_sessions:
            continue
        rows.append((
            str(sids[i]),
            int(segs[i]),
            int(caps[i]),
            int(fids[i]),
            str(maps[i]),
            float(thrs[i]),
            float(yaws[i]),
            float(pits[i]),
            float(rols[i]),
        ))
    # Strictly deterministic order by (session_id, segment_id, capture_ns)
    rows.sort(key=lambda r: (r[0], r[1], r[2]))
    if not rows:
        raise ValueError(f"Split '{split}' has 0 rows after filtering exclude_sessions={sorted(exclude_sessions)}.")

    return {
        "session_id": [r[0] for r in rows],
        "segment_id": [r[1] for r in rows],
        "capture_ns": [r[2] for r in rows],
        "frame_id": [r[3] for r in rows],
        "map": [r[4] for r in rows],
        "targets": np.asarray([[r[5], r[6], r[7], r[8]] for r in rows], dtype=np.float64),
    }


def _fmt(v: float | None, decimals: int = 4) -> str:
    return "N/A" if v is None else f"{v:.{decimals}f}"


def _build_run_report_md(
    run_id: str,
    created_at_utc: str,
    manifest: dict[str, Any],
    eval_split: str,
    results: dict[str, Any],
) -> str:
    lines = [
        f"# BC-00 Statistical Baselines Report — `{run_id}`",
        "",
        f"- **Timestamp (UTC):** `{created_at_utc}`",
        f"- **Snapshot:** `{manifest['snapshot_id']}` (`manifest_digest={manifest['manifest_digest'][:16]}…`)",
        f"- **Evaluation split:** `{eval_split}` (holdouts `test` e `ood` bloqueados até E05-I7)",
        f"- **Nota metodológica:** a etapa E05-I1 computou previamente métricas exploratórias de média/mediana sobre `test` e `ood`; na E05-I3 essas partições permanecem bloqueadas e não são utilizadas.",
        "",
    ]
    for regime_name, rdata in results["regimes"].items():
        lines.append(f"## Regime: `{regime_name}` (`train_n={rdata['train_samples']}` | sessões: `{', '.join(rdata['train_sessions'])}`)")
        lines.append("")
        lines.append("### Comparação alinhada ao subconjunto de persistência (`N = " + str(rdata["aligned_eval_samples"]) + "`)")
        lines.append("")
        lines.append("| Baseline | Eixo | MAE | RMSE | Bias | R² | Pearson r | Active-MAE | Active-RMSE | Neutral-MAE | Dir. Agree (Ativo) | NMAE | NRMSE |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for bid in ("BC-00A", "BC-00B", "BC-00C", "BC-00D"):
            m = rdata["aligned_subset"][bid]
            for ax in TARGET_ORDER:
                a = m["per_axis"][ax]
                lines.append(
                    f"| `{bid}` | `{ax}` | {_fmt(a['mae'])} | {_fmt(a['rmse'])} | {_fmt(a['bias'])} | "
                    f"{_fmt(a['r2'])} | {_fmt(a['pearson_r'])} | {_fmt(a['active_mae'])} | {_fmt(a['active_rmse'])} | "
                    f"{_fmt(a['neutral_mae'])} | {_fmt(a['direction_agreement_active'])} | {_fmt(a['nmae'])} | {_fmt(a['nrmse'])} |"
                )
        lines.append("")
    return "\n".join(lines) + "\n"


def run_baselines(
    *,
    config_path: Path,
    snapshot_dir: Path,
    experiments_root: Path,
    eval_split: str = "val",
    allow_holdout_eval: bool = False,
    run_id: str | None = None,
    sessions_root: Path | None = None,
) -> Path:
    enforce_split_access(eval_split, allow_holdout_eval=allow_holdout_eval)
    cfg = load_config(config_path)
    src_root = Path(sessions_root or cfg.sessions_root).resolve()
    created_at_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    resolved_run_id = run_id or f"{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}_{eval_split}_20hz_T1"

    with verified_snapshot_guard(snapshot_dir, sessions_root=src_root) as (manifest, check_runtime):
        eval_data = _load_split_table(snapshot_dir, eval_split)
        y_eval = eval_data["targets"]
        eval_sids = eval_data["session_id"]
        eval_segs = eval_data["segment_id"]
        eval_caps = eval_data["capture_ns"]
        eval_fids = eval_data["frame_id"]
        eval_maps = eval_data["map"]

        # Persistence aligned subset (identical across regimes since eval split is fixed)
        persistence = PersistenceBaseline()
        aligned_idx, y_eval_aligned, y_pred_pers = persistence.predict_aligned(
            y_eval,
            session_ids=eval_sids,
            segment_ids=eval_segs,
            capture_ns=eval_caps,
        )
        aligned_sids = [eval_sids[i] for i in aligned_idx]
        aligned_maps = [eval_maps[i] for i in aligned_idx]
        aligned_segs = [eval_segs[i] for i in aligned_idx]
        aligned_caps = [eval_caps[i] for i in aligned_idx]
        aligned_fids = [eval_fids[i] for i in aligned_idx]

        # Two explicit, reproducible training regimes (without modifying snapshot)
        regimes_spec = [
            ("full_train", frozenset()),
            ("no_i5_d_freeflight", frozenset({"i5_d_freeflight"})),
        ]

        regimes_out: dict[str, Any] = {}
        axis_csv_rows: list[dict[str, Any]] = []
        session_csv_rows: list[dict[str, Any]] = []
        pred_parquet_rows: list[dict[str, Any]] = []
        full_train_aligned_preds_for_plots: dict[str, np.ndarray] = {}

        for regime_name, excluded_train_sids in regimes_spec:
            train_data = _load_split_table(
                snapshot_dir, "train", exclude_sessions=excluded_train_sids
            )
            y_train = train_data["targets"]
            train_sessions = sorted(set(train_data["session_id"]))

            b_neutral = NeutralBaseline().fit(y_train)
            b_mean = MeanBaseline().fit(y_train)
            b_median = MedianBaseline().fit(y_train)

            full_metrics: dict[str, Any] = {}
            aligned_metrics: dict[str, Any] = {}
            baseline_params: dict[str, Any] = {}

            for model in (b_neutral, b_mean, b_median):
                bid = model.spec.baseline_id
                baseline_params[bid] = {
                    **asdict(model.spec),
                    **model.parameters_dict(),
                }
                yp_full = model.predict(len(y_eval))
                m_full = evaluate_predictions(
                    y_eval, yp_full, session_ids=eval_sids, maps=eval_maps
                )
                full_metrics[bid] = m_full
                ar, sr = flatten_metrics_for_csv(regime_name, bid, "full_split", m_full)
                axis_csv_rows.extend(ar)
                session_csv_rows.extend(sr)

                yp_aligned = yp_full[aligned_idx]
                m_aligned = evaluate_predictions(
                    y_eval_aligned, yp_aligned, session_ids=aligned_sids, maps=aligned_maps
                )
                aligned_metrics[bid] = m_aligned
                ar, sr = flatten_metrics_for_csv(regime_name, bid, "persistence_aligned", m_aligned)
                axis_csv_rows.extend(ar)
                session_csv_rows.extend(sr)

                if regime_name == "full_train":
                    full_train_aligned_preds_for_plots[bid] = yp_aligned

                # Record individual predictions for the aligned scope (and full for constants)
                for row_i in range(len(y_eval)):
                    pred_parquet_rows.append({
                        "regime": regime_name,
                        "baseline_id": bid,
                        "evaluation_scope": "full_split",
                        "split": eval_split,
                        "session_id": eval_sids[row_i],
                        "map": eval_maps[row_i],
                        "segment_id": eval_segs[row_i],
                        "frame_id": eval_fids[row_i],
                        "capture_ns": eval_caps[row_i],
                        "y_true_throttle": np.float32(y_eval[row_i, 0]),
                        "y_true_yaw": np.float32(y_eval[row_i, 1]),
                        "y_true_pitch": np.float32(y_eval[row_i, 2]),
                        "y_true_roll": np.float32(y_eval[row_i, 3]),
                        "y_pred_throttle": np.float32(yp_full[row_i, 0]),
                        "y_pred_yaw": np.float32(yp_full[row_i, 1]),
                        "y_pred_pitch": np.float32(yp_full[row_i, 2]),
                        "y_pred_roll": np.float32(yp_full[row_i, 3]),
                    })

            # BC-00D Persistence (aligned subset only)
            bid_d = persistence.spec.baseline_id
            baseline_params[bid_d] = asdict(persistence.spec)
            m_pers = evaluate_predictions(
                y_eval_aligned, y_pred_pers, session_ids=aligned_sids, maps=aligned_maps
            )
            aligned_metrics[bid_d] = m_pers
            ar, sr = flatten_metrics_for_csv(regime_name, bid_d, "persistence_aligned", m_pers)
            axis_csv_rows.extend(ar)
            session_csv_rows.extend(sr)
            if regime_name == "full_train":
                full_train_aligned_preds_for_plots[bid_d] = y_pred_pers

            for row_i in range(len(y_eval_aligned)):
                pred_parquet_rows.append({
                    "regime": regime_name,
                    "baseline_id": bid_d,
                    "evaluation_scope": "persistence_aligned",
                    "split": eval_split,
                    "session_id": aligned_sids[row_i],
                    "map": aligned_maps[row_i],
                    "segment_id": aligned_segs[row_i],
                    "frame_id": aligned_fids[row_i],
                    "capture_ns": aligned_caps[row_i],
                    "y_true_throttle": np.float32(y_eval_aligned[row_i, 0]),
                    "y_true_yaw": np.float32(y_eval_aligned[row_i, 1]),
                    "y_true_pitch": np.float32(y_eval_aligned[row_i, 2]),
                    "y_true_roll": np.float32(y_eval_aligned[row_i, 3]),
                    "y_pred_throttle": np.float32(y_pred_pers[row_i, 0]),
                    "y_pred_yaw": np.float32(y_pred_pers[row_i, 1]),
                    "y_pred_pitch": np.float32(y_pred_pers[row_i, 2]),
                    "y_pred_roll": np.float32(y_pred_pers[row_i, 3]),
                })

            regimes_out[regime_name] = {
                "train_sessions": train_sessions,
                "excluded_train_sessions_filter": sorted(excluded_train_sids),
                "train_samples": int(len(y_train)),
                "eval_split": eval_split,
                "eval_sessions": sorted(set(eval_sids)),
                "full_eval_samples": int(len(y_eval)),
                "aligned_eval_samples": int(len(y_eval_aligned)),
                "excluded_first_segment_frames_for_persistence": int(len(y_eval) - len(y_eval_aligned)),
                "baselines": baseline_params,
                "full_split": full_metrics,
                "aligned_subset": aligned_metrics,
            }

        # Re-verify snapshot and source sessions before writing outputs.
        check_runtime()

    # Persist standardized artifacts under experiments/behavioral_cloning/BC-00/<run_id>/
    run_dir = create_run_dir(experiments_root, "BC-00", resolved_run_id)
    plots_dir = run_dir / "plots"

    # Generate all 6 vector SVG plots using stdlib (zero extra dependencies)
    plot_target_distributions(
        y_eval,
        plots_dir / "target_distributions.svg",
        title=f"Distribuicao Real dos Comandos ({eval_split}, N={len(y_eval)}, 20 Hz)",
    )
    ft_aligned = regimes_out["full_train"]["aligned_subset"]
    plot_metric_comparison(
        ft_aligned,
        metric_key="mae",
        title=f"Comparacao de MAE por Eixo ({eval_split} alinhado, N={len(y_eval_aligned)})",
        y_label="MAE",
        out_path=plots_dir / "mae_comparison.svg",
    )
    plot_metric_comparison(
        ft_aligned,
        metric_key="rmse",
        title=f"Comparacao de RMSE por Eixo ({eval_split} alinhado, N={len(y_eval_aligned)})",
        y_label="RMSE",
        out_path=plots_dir / "rmse_comparison.svg",
    )
    plot_metric_comparison(
        ft_aligned,
        metric_key="active_mae",
        title=f"Comparacao de Active-MAE por Eixo ({eval_split} alinhado, |y - centro| > 0.05)",
        y_label="Active-MAE",
        out_path=plots_dir / "active_mae_comparison.svg",
    )
    elapsed_s = (np.asarray(aligned_caps, dtype=np.float64) - float(aligned_caps[0])) / 1e9
    plot_temporal_comparison(
        elapsed_s,
        y_eval_aligned,
        full_train_aligned_preds_for_plots,
        plots_dir / "temporal_comparison.svg",
        title=f"Comparacao Temporal: Real vs Baselines ({eval_split}, 20 Hz)",
    )
    plot_residual_distributions(
        y_eval_aligned,
        full_train_aligned_preds_for_plots,
        plots_dir / "residual_distributions.svg",
        title=f"Distribuicao dos Residuos (pred - real) ({eval_split} alinhado)",
    )

    metrics_payload = {
        "experiment_id": "BC-00",
        "run_id": resolved_run_id,
        "created_at_utc": created_at_utc,
        "snapshot_id": manifest["snapshot_id"],
        "snapshot_manifest_digest": manifest["manifest_digest"],
        "eval_split": eval_split,
        "holdout_splits_locked": ["test", "ood"],
        "evaluation_contract": {
            "target_order": list(TARGET_ORDER),
            "axis_centers": AXIS_CENTERS,
            "axis_spans": AXIS_SPANS,
            "active_threshold": ACTIVE_THRESHOLD,
            "bias_definition": "prediction_minus_ground_truth",
            "undefined_correlation_value": None,
        },
        "dependencies": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "torchvision": torchvision.__version__,
            "numpy": np.__version__,
            "pyarrow": pa.__version__,
            "Pillow": PIL.__version__,
            "plots_backend": "python_stdlib_svg (no external plotting library installed)",
        },
        "limitations": [
            "A etapa E05-I1 calculou previamente metricas exploratorias de media e mediana sobre test e ood; na E05-I3 os holdouts permaneceram bloqueados.",
            "BC-00D (Persistence) utiliza o comando humano anterior (t-1) e serve apenas como referencia diagnostica de autocorrelacao temporal, nao como politica visual executavel.",
            "A ablacao sem i5_d_freeflight mede exclusivamente o efeito sobre baselines estatisticos constantes, nao o efeito causal de colisoes ou o desempenho de uma futura CNN.",
            "validation contem uma unica sessao (i5_c_controlled, 30.05 s, 602 amostras a 20 Hz).",
        ],
        "regimes": regimes_out,
    }

    write_json(run_dir / "metrics.json", metrics_payload)
    write_axis_csv(run_dir / "metrics_by_axis.csv", axis_csv_rows)
    write_session_csv(run_dir / "metrics_by_session.csv", session_csv_rows)
    write_predictions_parquet(run_dir / "predictions.parquet", pred_parquet_rows)
    write_json(
        run_dir / "experiment_config.json",
        {
            "config_path": str(config_path),
            "eval_split": eval_split,
            "allow_holdout_eval": allow_holdout_eval,
            "ablation_regimes": ["full_train", "no_i5_d_freeflight"],
            "base_config": cfg.to_dict(),
        },
    )
    write_json(run_dir / "dataset_manifest.json", manifest)
    (run_dir / "report.md").write_text(
        _build_run_report_md(resolved_run_id, created_at_utc, manifest, eval_split, metrics_payload),
        encoding="utf-8",
    )
    return run_dir


def main() -> int:
    parser = argparse.ArgumentParser(description="Execute BC-00 statistical baselines on verified snapshot.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "bc" / "experiment_v0.json")
    parser.add_argument("--snapshot-dir", type=Path, default=DEFAULT_SNAPSHOT)
    parser.add_argument(
        "--experiments-root",
        type=Path,
        default=REPO_ROOT / "experiments" / "behavioral_cloning",
    )
    parser.add_argument("--eval-split", type=str, default="val")
    parser.add_argument("--allow-holdout-eval", action="store_true")
    parser.add_argument("--run-id", type=str, default=None)
    args = parser.parse_args()

    run_dir = run_baselines(
        config_path=args.config,
        snapshot_dir=args.snapshot_dir,
        experiments_root=args.experiments_root,
        eval_split=args.eval_split,
        allow_holdout_eval=args.allow_holdout_eval,
        run_id=args.run_id,
    )
    print(f"BC-00 run completed: {run_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
