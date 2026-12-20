"""Standalone and post-training evaluation engine for all BC neural checkpoints (BC-01..BC-05).

Supports single-frame (T=1) and causal temporal (T in {4, 8, 16}) architectures, snapshot and
official ImageNet normalizations, recalculated statistical baselines, contextual activity metrics,
temporal episode metrics, natural-piloting preservation, and common T=8 target alignment.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import torch

from neuropilot.bc.config import TARGET_ORDER
from neuropilot.bc.dataloader import build_dataloader
from neuropilot.bc.dataset import BCDataset
from neuropilot.bc.evaluation.activity_metrics import compute_activity_and_natural_piloting_metrics
from neuropilot.bc.evaluation.artifacts import (
    flatten_metrics_for_csv,
    write_axis_csv,
    write_json,
    write_predictions_parquet,
    write_session_csv,
)
from neuropilot.bc.evaluation.baselines import (
    MeanBaseline,
    MedianBaseline,
    NeutralBaseline,
    PersistenceBaseline,
)
from neuropilot.bc.evaluation.diagnostics import (
    compute_prediction_diagnostics,
    save_worst_errors_contact_sheet,
)
from neuropilot.bc.evaluation.event_metrics import evaluate_temporal_events
from neuropilot.bc.evaluation.metrics import (
    ACTIVE_THRESHOLD,
    AXIS_CENTERS,
    AXIS_SPANS,
    enforce_split_access,
    evaluate_predictions,
)
from neuropilot.bc.evaluation.plots import (
    plot_learning_curves,
    plot_loss_by_axis,
    plot_metric_comparison,
    plot_real_vs_pred_axis,
    plot_residual_distributions,
    plot_scatter_real_vs_pred,
    plot_temporal_comparison,
)
from neuropilot.bc.models.registry import get_model_sequence_length
from neuropilot.bc.snapshot import SnapshotIntegrityError, verified_snapshot_guard
from neuropilot.bc.training.trainer import (
    RunInvalidatedError,
    load_model_from_checkpoint,
    resolve_device,
    sha256_file,
)
from neuropilot.bc.transforms import RGBNormalizer, resolve_normalizer

COMMON_ALIGNMENT_SEQ_LENGTH = 8
REPO_ROOT = Path(__file__).resolve().parents[4]


def _portable_path_str(path: Path) -> str:
    """Return POSIX path relative to repo root when inside the repository, else absolute string."""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(resolved)


def verify_predictions_parquet_integrity(
    predictions_path: Path,
    evaluation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Verify predictions.parquet SHA-256 against evaluation.json, distinguishing legacy artifacts.

    - If `evaluation.json` records `predictions_parquet_sha256`, raises `ValueError` on mismatch.
    - If `evaluation.json` predates `predictions_parquet_sha256`, records the current hash explicitly
      as `historical_unverified_checksum_absent` without claiming retroactive integrity since creation.
    """
    p = Path(predictions_path)
    if not p.is_file():
        raise FileNotFoundError(f"Missing predictions.parquet: {p}")
    actual_sha = sha256_file(p)
    actual_bytes = p.stat().st_size
    recorded_sha = (evaluation or {}).get("predictions_parquet_sha256")
    recorded_bytes = (evaluation or {}).get("predictions_parquet_bytes")
    if recorded_sha is not None:
        if actual_sha != recorded_sha:
            raise ValueError(
                f"predictions.parquet SHA-256 mismatch for {p}: "
                f"expected {recorded_sha}, got {actual_sha}."
            )
        if recorded_bytes is not None and int(recorded_bytes) != actual_bytes:
            raise ValueError(
                f"predictions.parquet size mismatch for {p}: "
                f"expected {recorded_bytes} bytes, got {actual_bytes} bytes."
            )
        return {
            "status": "verified_against_evaluation_checksum",
            "recorded_sha256": str(recorded_sha),
            "current_sha256": actual_sha,
            "bytes": actual_bytes,
        }
    return {
        "status": "historical_unverified_checksum_absent",
        "recorded_sha256": None,
        "current_sha256_at_comparison": actual_sha,
        "bytes": actual_bytes,
        "note": (
            "Historical evaluation.json predates predictions_parquet_sha256; current hash is "
            "recorded for traceability only and does not constitute retroactive proof of integrity "
            "since original artifact creation."
        ),
    }


def _fmt(v: float | None, decimals: int = 4) -> str:
    return "N/A" if v is None else f"{v:.{decimals}f}"


def _load_train_targets_for_baselines(
    snapshot_dir: Path,
    exclude_sessions: frozenset[str],
) -> np.ndarray:
    table = pq.read_table(
        snapshot_dir / "index.parquet",
        columns=["split", "session_id", "segment_id", "capture_ns", "throttle", "yaw", "pitch", "roll"],
    )
    splits = table["split"].to_pylist()
    sids = table["session_id"].to_pylist()
    segs = table["segment_id"].to_pylist()
    caps = table["capture_ns"].to_pylist()
    thrs = table["throttle"].to_pylist()
    yaws = table["yaw"].to_pylist()
    pits = table["pitch"].to_pylist()
    rols = table["roll"].to_pylist()

    rows = []
    for i, sp in enumerate(splits):
        if sp != "train" or str(sids[i]) in exclude_sessions:
            continue
        rows.append((str(sids[i]), int(segs[i]), int(caps[i]), float(thrs[i]), float(yaws[i]), float(pits[i]), float(rols[i])))
    rows.sort(key=lambda r: (r[0], r[1], r[2]))
    if not rows:
        raise ValueError(f"Empty train targets after exclude_sessions={sorted(exclude_sessions)}")
    return np.asarray([[r[3], r[4], r[5], r[6]] for r in rows], dtype=np.float64)


def _load_history_csv(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8", newline="") as f:
        for raw in csv.DictReader(f):
            row: dict[str, Any] = {}
            for k, v in raw.items():
                if v is None or v == "":
                    row[k] = None
                elif k in ("epoch", "early_stop_counter", "batches_this_epoch", "optimizer_steps_total"):
                    row[k] = int(v)
                elif k == "is_best":
                    row[k] = v.lower() == "true"
                else:
                    try:
                        row[k] = float(v)
                    except ValueError:
                        row[k] = v
            rows.append(row)
    return rows


def _resolve_eval_normalizer(
    ckpt: dict[str, Any],
    manifest: dict[str, Any],
) -> tuple[RGBNormalizer, dict[str, Any]]:
    ckpt_norm = ckpt.get("normalization")
    if isinstance(ckpt_norm, dict) and "mean" in ckpt_norm and "std" in ckpt_norm:
        return RGBNormalizer.from_dict(ckpt_norm), dict(ckpt_norm)
    train_cfg = ckpt.get("training_config") or {}
    policy = str(train_cfg.get("normalization_policy", "official_snapshot_v3_train_only"))
    return resolve_normalizer(policy, manifest["normalization"])


def _compute_common_t8_indices(
    meta_rows: list[dict[str, Any]],
    snapshot_dir: Path,
    eval_split: str,
    manifest: dict[str, Any],
) -> list[int]:
    """Return indices into `meta_rows` matching the exact eligible target frames for T=8."""
    t8_ds = BCDataset(
        snapshot_dir,
        split=eval_split,
        sequence_length=COMMON_ALIGNMENT_SEQ_LENGTH,
        normalize=False,
        verify_source_eligibility=False,
        manifest=manifest,
    )
    target_keys = {
        (m["session_id"], int(m["segment_id"]), int(m["frame_id"]), int(m["capture_ns"]))
        for m in (t8_ds.get_sample_metadata(i) for i in range(len(t8_ds)))
    }
    return [
        idx
        for idx, r in enumerate(meta_rows)
        if (r["session_id"], int(r["segment_id"]), int(r["frame_id"]), int(r["capture_ns"])) in target_keys
    ]


def _build_eval_report_md(eval_payload: dict[str, Any]) -> str:
    exp_id = eval_payload["experiment_id"]
    model_key = eval_payload.get("primary_model_key", exp_id)
    arch = eval_payload.get("architecture", "CompactCNN")
    seq_len = int(eval_payload.get("sequence_length", 1))
    run_id = eval_payload["run_id"]
    regime = eval_payload["regime"]
    seed = eval_payload["seed"]
    split = eval_payload["eval_split"]
    n_full = eval_payload["full_eval_samples"]
    n_aligned = eval_payload["aligned_eval_samples"]

    lines = [
        f"# {exp_id} ({arch}, T={seq_len}) Evaluation Report — `{run_id}`",
        "",
        f"- **Evaluated at (UTC):** `{eval_payload['evaluated_at_utc']}`",
        f"- **Architecture:** `{arch}` (`T={seq_len}`)",
        f"- **Checkpoint:** `{eval_payload['checkpoint_path']}` (epoch `{eval_payload['checkpoint_epoch']}`, SHA-256 `{eval_payload['checkpoint_sha256'][:16]}…`)",
        f"- **Run Status:** `{eval_payload['run_status']}` (`promotable={eval_payload['promotable']}`)",
        f"- **Regime:** `{regime}` | **Seed:** `{seed}`",
        f"- **Snapshot:** `{eval_payload['snapshot_id']}` (`manifest_digest={eval_payload['snapshot_manifest_digest'][:16]}…`)",
        f"- **Evaluation Split:** `{split}` (`N={n_full}` full; `N={n_aligned}` persistence-aligned; holdouts `test`/`ood` locked)",
        "",
        f"## 1. Full Split Comparison (`N = {n_full}` — {model_key} vs Constant Baselines)",
        "",
        "| Model | Axis | MAE | RMSE | Bias | R² | Pearson r | Active-MAE | Active-RMSE | Neutral-MAE | Dir. Agree (Active) | NMAE | NRMSE |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for mk in (model_key, "BC-00A", "BC-00B", "BC-00C"):
        m = eval_payload["full_split"][mk]
        for ax in TARGET_ORDER:
            a = m["per_axis"][ax]
            lines.append(
                f"| `{mk}` | `{ax}` | {_fmt(a['mae'])} | {_fmt(a['rmse'])} | {_fmt(a['bias'])} | "
                f"{_fmt(a['r2'])} | {_fmt(a['pearson_r'])} | {_fmt(a['active_mae'])} | {_fmt(a['active_rmse'])} | "
                f"{_fmt(a['neutral_mae'])} | {_fmt(a['direction_agreement_active'])} | {_fmt(a['nmae'])} | {_fmt(a['nrmse'])} |"
            )
        mc = m["macro"]
        lines.append(
            f"| `{mk}` | **Macro** | **{_fmt(mc['macro_mae'])}** | **{_fmt(mc['macro_rmse'])}** | — | — | — | "
            f"**{_fmt(mc['macro_active_mae'])}** | **{_fmt(mc['macro_active_rmse'])}** | **{_fmt(mc['macro_neutral_mae'])}** | "
            f"**{_fmt(mc['macro_direction_agreement_active'])}** | **{_fmt(mc['macro_nmae'])}** | **{_fmt(mc['macro_nrmse'])}** |"
        )

    lines.extend([
        "",
        f"## 2. Persistence-Aligned Diagnostic Comparison (`N = {n_aligned}` — First Frame of Each Segment Excluded)",
        "",
        "| Model | Macro MAE | Macro RMSE | Macro Active-MAE | Macro Active-RMSE | Macro NMAE | Macro NRMSE |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for mk in (model_key, "BC-00A", "BC-00B", "BC-00C", "BC-00D"):
        mc = eval_payload["aligned_subset"][mk]["macro"]
        lines.append(
            f"| `{mk}` | {_fmt(mc['macro_mae'])} | {_fmt(mc['macro_rmse'])} | "
            f"{_fmt(mc['macro_active_mae'])} | {_fmt(mc['macro_active_rmse'])} | "
            f"{_fmt(mc['macro_nmae'])} | {_fmt(mc['macro_nrmse'])} |"
        )

    diag = eval_payload["diagnostics"]
    lines.extend([
        "",
        "## 3. Prediction Diagnostics",
        "",
        "| Axis | True Mean±Std | Pred Mean±Std | Std Ratio | True Neut% | Pred Neut% | Active Amp Ratio | True AC1 | Pred AC1 | Smooth Ratio | Rapid Trans. MAE |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for ax in TARGET_ORDER:
        d = diag["per_axis"][ax]
        td = d["true_distribution"]
        pd = d["pred_distribution"]
        tn = f"{d['true_neutral_frac'] * 100:.1f}%" if d["true_neutral_frac"] is not None else "N/A"
        pn = f"{d['pred_neutral_frac'] * 100:.1f}%" if d["pred_neutral_frac"] is not None else "N/A"
        lines.append(
            f"| `{ax}` | {_fmt(td['mean'], 3)}±{_fmt(td['std'], 3)} | {_fmt(pd['mean'], 3)}±{_fmt(pd['std'], 3)} | "
            f"{_fmt(d['pred_to_true_std_ratio'], 3)} | {tn} | {pn} | "
            f"{_fmt(d['active_amplitude_ratio_pred_over_true'], 3)} | "
            f"{_fmt(d['true_lag1_autocorr'], 3)} | {_fmt(d['pred_lag1_autocorr'], 3)} | "
            f"{_fmt(d['step_smoothness_ratio_pred_over_true'], 3)} | {_fmt(d['rapid_transition_mae'], 4)} |"
        )

    act = eval_payload.get("activity_metrics")
    if act:
        lines.extend([
            "",
            "## 4. Contextual Activity, Direction & Intensity Metrics (`|action - center| > 0.05`)",
            "",
            "| Axis | True Act% | Pred Act% | Precision | Recall | Active F1 | FAR (FPR) | FNR | TP/FP/FN/TN | Dir Acc (True Act) | Dir Acc (Both Act) | Int. MAE (True Act) | Extreme MAE |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|",
        ])
        for ax in TARGET_ORDER:
            a = act["per_axis"][ax]
            cm = a["confusion_matrix"]
            di = a["direction_and_intensity"]
            ta = f"{a['true_active_rate'] * 100:.1f}%" if a["true_active_rate"] is not None else "N/A"
            pa = f"{a['pred_active_rate'] * 100:.1f}%" if a["pred_active_rate"] is not None else "N/A"
            lines.append(
                f"| `{ax}` | {ta} | {pa} | {_fmt(a['active_precision'], 3)} | {_fmt(a['active_recall'], 3)} | "
                f"{_fmt(a['active_f1'], 3)} | {_fmt(a['false_activation_rate'], 3)} | {_fmt(a['false_negative_rate'], 3)} | "
                f"{cm['tp']}/{cm['fp']}/{cm['fn']}/{cm['tn']} | {_fmt(di['direction_accuracy_on_true_active'], 3)} | "
                f"{_fmt(di['direction_accuracy_on_both_active'], 3)} | {_fmt(di['intensity_mae_on_true_active'], 4)} | "
                f"{_fmt(di['extreme_mae'], 4)} |"
            )

    ev = eval_payload.get("event_metrics")
    if ev:
        lines.extend([
            "",
            f"## 5. Temporal Activity Episodes (One-to-One Matching, ±{ev['tolerance_ms']:.0f} ms)",
            "",
            "| Axis | True Eps | Pred Eps | Matched | Missed | Spurious | Event Prec | Event Rec | Event F1 | Onset Delay Mean (ms) | Dur. MAE (ms) | Max Int. MAE |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for ax in TARGET_ORDER:
            e = ev["per_axis"][ax]
            lines.append(
                f"| `{ax}` | {e['n_true_episodes']} | {e['n_pred_episodes']} | {e['matched_episodes']} | "
                f"{e['missed_episodes']} | {e['spurious_episodes']} | {_fmt(e['event_precision'], 3)} | "
                f"{_fmt(e['event_recall'], 3)} | {_fmt(e['event_f1'], 3)} | "
                f"{_fmt(e['onset_delay_ms']['mean'], 1)} | {_fmt(e['duration_error_ms']['mae_ms'], 1)} | "
                f"{_fmt(e['max_intensity_error']['mae'], 4)} |"
            )

    ov = diag["overfitting"]
    if ov.get("available"):
        lines.extend([
            "",
            "## 6. Overfitting & Train/Val Gap (Scale-Consistent Revision v2.1)",
            "",
        ])
        pv = ov.get("physical_validation")
        if pv:
            lines.append(
                f"- **Physical validation (official `best.pt` selection):** best epoch `{pv['best_epoch']}` "
                f"(`val_loss={_fmt(pv['best_val_loss'])}`) → final epoch `{pv['final_epoch']}` "
                f"(`val_loss={_fmt(pv['final_val_loss'])}`, degradation `{_fmt(pv['val_degradation_after_best'])}`)"
            )
        if ov.get("comparable"):
            c_tr_b = ov.get("comparable_train_loss_at_best_epoch", ov.get("train_loss_at_best_epoch"))
            c_va_b = ov.get("comparable_val_loss_at_best_epoch", ov.get("best_val_loss"))
            c_tr_f = ov.get("comparable_train_loss_at_final_epoch", ov.get("final_train_loss"))
            c_va_f = ov.get("comparable_val_loss_at_final_epoch", ov.get("final_val_loss"))
            lines.extend([
                f"- **Comparable train/val space (`{ov.get('comparison_space')}`):**",
                f"  - **Best epoch (`{ov['best_epoch']}`):** Train `{_fmt(c_tr_b)}` vs Val `{_fmt(c_va_b)}` (ratio `val/train = {_fmt(ov['val_over_train_at_best_epoch'], 3)}`, diff `{_fmt(ov['val_minus_train_at_best_epoch'])}`)",
                f"  - **Final epoch (`{ov['final_epoch']}`):** Train `{_fmt(c_tr_f)}` vs Val `{_fmt(c_va_f)}` (ratio `val/train = {_fmt(ov['val_over_train_at_final_epoch'], 3)}`, diff `{_fmt(ov['val_minus_train_at_final_epoch'])}`)",
            ])
        else:
            lines.append(
                f"- **Comparable train/val gap:** indisponível (`{ov.get('unavailability_reason')}`; razões/diferenças entre escalas incompatíveis não são calculadas)."
            )
        opt = ov.get("optimization_space")
        if opt and opt.get("space") != ov.get("comparison_space"):
            lines.append(
                f"- **Optimization space (`{opt['space']}`):** best ep Train `{_fmt(opt['train_at_best_epoch'])}` vs Val `{_fmt(opt['val_at_best_epoch'])}` "
                f"(ratio `{_fmt(opt['val_over_train_at_best_epoch'], 3)}`); final ep Train `{_fmt(opt['train_at_final_epoch'])}` vs Val `{_fmt(opt['val_at_final_epoch'])}` "
                f"(ratio `{_fmt(opt['val_over_train_at_final_epoch'], 3)}`)"
            )

    lines.extend([
        "",
        "## 7. Top Validation Errors (For Visual Inspection)",
        "",
        "| Rank | Session | Frame | Elapsed (s) | Dominant Axis | Norm Err | True (T, Y, P, R) | Pred (T, Y, P, R) |",
        "|---:|---|---:|---:|---|---:|---|---|",
    ])
    for err in diag["top_errors"][:10]:
        yt = err["y_true"]
        yp = err["y_pred"]
        lines.append(
            f"| {err['rank']} | `{err['session_id']}` | {err['frame_id']} | {err['elapsed_s']:.2f} | "
            f"`{err['dominant_axis']}` | {err['mean_normalized_abs_error']:.4f} | "
            f"({yt['throttle']:.2f}, {yt['yaw']:+.2f}, {yt['pitch']:+.2f}, {yt['roll']:+.2f}) | "
            f"({yp['throttle']:.2f}, {yp['yaw']:+.2f}, {yp['pitch']:+.2f}, {yp['roll']:+.2f}) |"
        )

    lines.extend([
        "",
        "## 8. Governance & Scientific Caveats",
        "- Offline validation metrics do **NOT** prove closed-loop autonomous flight capability in the FPV simulator.",
        "- Holdout splits (`test`, `ood`) remain locked until E05-I7.",
        "- Throttle center (`0.5`) is a statistical reference, not physical absence of power.",
        "- Visual inspection of worst-error samples (`plots/worst_val_errors_grid.png` when generated) distinguishes human observation from automatic inference; no definitive behavior labels are generated automatically.",
    ])
    return "\n".join(lines) + "\n"


def evaluate_checkpoint(
    checkpoint_path: Path,
    *,
    snapshot_dir: Path | None = None,
    sessions_root: Path | None = None,
    output_dir: Path | None = None,
    eval_split: str = "val",
    allow_holdout_eval: bool = False,
    device_str: str = "auto",
    batch_size: int = 64,
    num_workers: int = 0,
    save_worst_frames: bool = True,
    allow_invalid_run_eval: bool = False,
) -> dict[str, Any]:
    """Evaluate a saved BC checkpoint (BC-01..BC-05) on `eval_split` against recalculated baselines."""
    enforce_split_access(eval_split, allow_holdout_eval=allow_holdout_eval)

    ckpt_path = Path(checkpoint_path).resolve()
    device = resolve_device(device_str)
    model, ckpt = load_model_from_checkpoint(ckpt_path, device=device)

    model_dir = ckpt_path.parent
    run_id = str(ckpt.get("run_id") or model_dir.name)
    experiment_id = str(ckpt.get("experiment_id") or "BC-01")
    model_key = experiment_id
    arch_name = str(ckpt.get("model_class") or ckpt.get("model_config", {}).get("architecture", "CompactCNN"))
    seq_len = int(ckpt.get("sequence_length") or get_model_sequence_length(model))
    regime = str(ckpt.get("regime") or "full_train")
    seed = int(ckpt.get("seed", 0))
    train_cfg = ckpt.get("training_config") or {}

    run_state_path = model_dir / "run_state.json"
    run_state = json.loads(run_state_path.read_text(encoding="utf-8")) if run_state_path.is_file() else {}
    run_status = str(run_state.get("status", "unknown"))
    promotable = bool(run_state.get("promotable", False))
    if run_status == "invalid" and not allow_invalid_run_eval:
        raise RunInvalidatedError(
            f"Refusing to evaluate/promote invalidated run '{run_id}': {run_state.get('invalidation_reason')}"
        )

    resolved_snapshot_dir = Path(snapshot_dir or train_cfg.get("snapshot_dir", "")).resolve()
    resolved_sessions_root = Path(sessions_root or train_cfg.get("sessions_root", "data/sessions")).resolve()
    exclude_train_sessions = frozenset(str(s) for s in train_cfg.get("exclude_train_sessions", ()))

    if output_dir is not None:
        exp_dir = Path(output_dir).resolve()
    elif run_state.get("experiment_dir"):
        exp_dir = Path(run_state["experiment_dir"]).resolve()
    else:
        exp_dir = Path(train_cfg.get("experiments_root", "experiments/behavioral_cloning")).resolve() / experiment_id / run_id
    exp_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = exp_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    with verified_snapshot_guard(resolved_snapshot_dir, sessions_root=resolved_sessions_root) as (manifest, check_runtime):
        expected_digest = ckpt.get("snapshot_manifest_digest")
        if expected_digest and expected_digest != manifest["manifest_digest"]:
            raise SnapshotIntegrityError(
                f"Checkpoint snapshot_manifest_digest ({expected_digest}) does not match current snapshot ({manifest['manifest_digest']})."
            )

        normalizer, normalization_meta = _resolve_eval_normalizer(ckpt, manifest)
        target_hz = int(manifest["config"]["sampling"]["target_hz"])
        nominal_dt_ms = 1000.0 / float(target_hz)

        eval_ds = BCDataset(
            resolved_snapshot_dir,
            split=eval_split,
            sequence_length=seq_len,
            normalize=True,
            normalizer=normalizer,
            verify_source_eligibility=False,
            manifest=manifest,
        )
        eval_loader = build_dataloader(
            eval_ds,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=False,
            seed=seed,
            shuffle=False,
            drop_last=False,
        )

        # Deterministic inference in eval mode (FP32 for exact reproducibility)
        preds_chunks: list[np.ndarray] = []
        targets_chunks: list[np.ndarray] = []
        model.eval()
        with torch.no_grad():
            for batch in eval_loader:
                imgs = batch["image"].to(device)
                out = model(imgs).detach().cpu().numpy().astype(np.float64)
                preds_chunks.append(out)
                targets_chunks.append(batch["target"].numpy().astype(np.float64))

        y_pred = np.vstack(preds_chunks)
        y_true = np.vstack(targets_chunks)

        meta_rows = [eval_ds.get_sample_metadata(i) for i in range(len(eval_ds))]
        eval_sids = [r["session_id"] for r in meta_rows]
        eval_maps = [r["map"] for r in meta_rows]
        eval_segs = [r["segment_id"] for r in meta_rows]
        eval_fids = [r["frame_id"] for r in meta_rows]
        eval_caps = [r["capture_ns"] for r in meta_rows]

        # Recalculate constant baselines strictly on the corresponding train split
        y_train_for_baselines = _load_train_targets_for_baselines(resolved_snapshot_dir, exclude_train_sessions)
        b_neutral = NeutralBaseline().fit(y_train_for_baselines)
        b_mean = MeanBaseline().fit(y_train_for_baselines)
        b_median = MedianBaseline().fit(y_train_for_baselines)
        b_pers = PersistenceBaseline()

        full_preds: dict[str, np.ndarray] = {
            model_key: y_pred,
            "BC-00A": b_neutral.predict(len(y_true)),
            "BC-00B": b_mean.predict(len(y_true)),
            "BC-00C": b_median.predict(len(y_true)),
        }
        full_metrics: dict[str, Any] = {}
        axis_csv_rows: list[dict[str, Any]] = []
        session_csv_rows: list[dict[str, Any]] = []

        for key, yp_arr in full_preds.items():
            m = evaluate_predictions(y_true, yp_arr, session_ids=eval_sids, maps=eval_maps)
            full_metrics[key] = m
            ar, sr = flatten_metrics_for_csv(regime, key, "full_split", m)
            axis_csv_rows.extend(ar)
            session_csv_rows.extend(sr)

        # Persistence-aligned subset evaluation
        aligned_idx, y_true_aligned, y_pred_pers = b_pers.predict_aligned(
            y_true,
            session_ids=eval_sids,
            segment_ids=eval_segs,
            capture_ns=eval_caps,
        )
        aligned_sids = [eval_sids[i] for i in aligned_idx]
        aligned_maps = [eval_maps[i] for i in aligned_idx]

        aligned_preds: dict[str, np.ndarray] = {
            model_key: y_pred[aligned_idx],
            "BC-00A": full_preds["BC-00A"][aligned_idx],
            "BC-00B": full_preds["BC-00B"][aligned_idx],
            "BC-00C": full_preds["BC-00C"][aligned_idx],
            "BC-00D": y_pred_pers,
        }
        aligned_metrics: dict[str, Any] = {}
        for key, yp_arr in aligned_preds.items():
            m = evaluate_predictions(y_true_aligned, yp_arr, session_ids=aligned_sids, maps=aligned_maps)
            aligned_metrics[key] = m
            ar, sr = flatten_metrics_for_csv(regime, key, "persistence_aligned", m)
            axis_csv_rows.extend(ar)
            session_csv_rows.extend(sr)

        # Common T=8 aligned subset for exact cross-architecture comparability (T=1 vs T=8)
        common_t8_payload: dict[str, Any] | None = None
        if seq_len <= COMMON_ALIGNMENT_SEQ_LENGTH:
            t8_indices = _compute_common_t8_indices(meta_rows, resolved_snapshot_dir, eval_split, manifest)
            if t8_indices:
                yt_t8 = y_true[t8_indices]
                yp_t8 = y_pred[t8_indices]
                sids_t8 = [eval_sids[i] for i in t8_indices]
                maps_t8 = [eval_maps[i] for i in t8_indices]
                segs_t8 = [eval_segs[i] for i in t8_indices]
                fids_t8 = [eval_fids[i] for i in t8_indices]
                caps_t8 = [eval_caps[i] for i in t8_indices]

                # Recalculate persistence strictly on the common T=8 targets (using full eval history)
                t8_set = set(t8_indices)
                pers_t8_map = {orig_i: p_row for orig_i, p_row in zip(aligned_idx, y_pred_pers) if orig_i in t8_set}
                t8_models: dict[str, Any] = {
                    model_key: evaluate_predictions(yt_t8, yp_t8, session_ids=sids_t8, maps=maps_t8),
                    "BC-00A": evaluate_predictions(yt_t8, b_neutral.predict(len(yt_t8)), session_ids=sids_t8, maps=maps_t8),
                    "BC-00B": evaluate_predictions(yt_t8, b_mean.predict(len(yt_t8)), session_ids=sids_t8, maps=maps_t8),
                    "BC-00C": evaluate_predictions(yt_t8, b_median.predict(len(yt_t8)), session_ids=sids_t8, maps=maps_t8),
                }
                if len(pers_t8_map) == len(t8_indices):
                    yp_pers_t8 = np.vstack([pers_t8_map[i] for i in t8_indices])
                    t8_models["BC-00D"] = evaluate_predictions(yt_t8, yp_pers_t8, session_ids=sids_t8, maps=maps_t8)

                common_t8_payload = {
                    "reference_sequence_length": COMMON_ALIGNMENT_SEQ_LENGTH,
                    "n_samples": int(len(t8_indices)),
                    "models": t8_models,
                    "diagnostics": compute_prediction_diagnostics(
                        yt_t8,
                        yp_t8,
                        session_ids=sids_t8,
                        segment_ids=segs_t8,
                        frame_ids=fids_t8,
                        capture_ns=caps_t8,
                        history=None,
                        top_k_errors=10,
                    ),
                    "activity_metrics": compute_activity_and_natural_piloting_metrics(
                        yt_t8,
                        yp_t8,
                        session_ids=sids_t8,
                        segment_ids=segs_t8,
                        capture_ns=caps_t8,
                        nominal_dt_ms=nominal_dt_ms,
                    ),
                    "event_metrics": evaluate_temporal_events(
                        yt_t8,
                        yp_t8,
                        session_ids=sids_t8,
                        segment_ids=segs_t8,
                        capture_ns=caps_t8,
                        nominal_dt_ms=nominal_dt_ms,
                    ),
                }

        # Load training history if available
        history = _load_history_csv(exp_dir / "training_history.csv")
        if not history and ckpt.get("history"):
            history = list(ckpt["history"])

        # Diagnostics + new E05-I5/I6 activity, event, and natural-piloting metrics
        action_rep = (ckpt.get("model_config") or {}).get("action_representation")
        is_weighted = bool(train_cfg.get("is_weighted_loss", False))
        diagnostics = compute_prediction_diagnostics(
            y_true,
            y_pred,
            session_ids=eval_sids,
            segment_ids=eval_segs,
            frame_ids=eval_fids,
            capture_ns=eval_caps,
            history=history,
            top_k_errors=12,
            is_weighted_loss=is_weighted,
            action_representation=action_rep,
        )
        activity_metrics = compute_activity_and_natural_piloting_metrics(
            y_true,
            y_pred,
            session_ids=eval_sids,
            segment_ids=eval_segs,
            capture_ns=eval_caps,
            nominal_dt_ms=nominal_dt_ms,
        )
        event_metrics = evaluate_temporal_events(
            y_true,
            y_pred,
            session_ids=eval_sids,
            segment_ids=eval_segs,
            capture_ns=eval_caps,
            nominal_dt_ms=nominal_dt_ms,
        )

        # Optional visual inspection grid of worst validation errors
        worst_grid_path: Path | None = None
        if save_worst_frames and diagnostics["top_errors"]:
            worst_grid_path = save_worst_errors_contact_sheet(
                eval_ds,
                diagnostics["top_errors"],
                plots_dir / "worst_val_errors_grid.png",
            )

        check_runtime()

    # Generate all required SVG plots
    generated_plots: list[str] = []
    if history:
        p = plot_learning_curves(
            history,
            plots_dir / "learning_curves.svg",
            title=f"{model_key} {arch_name} Learning Curves ({run_id})",
        )
        generated_plots.append(p.name)
        p = plot_loss_by_axis(
            history,
            plots_dir / "loss_by_axis.svg",
            title=f"{model_key} {arch_name} Loss por Eixo ({run_id})",
        )
        generated_plots.append(p.name)

    elapsed_s = (np.asarray(eval_caps, dtype=np.float64) - float(eval_caps[0])) / 1e9 if eval_caps else np.array([])
    for col_idx, ax in enumerate(TARGET_ORDER):
        p = plot_real_vs_pred_axis(
            elapsed_s,
            y_true[:, col_idx],
            y_pred[:, col_idx],
            axis=ax,
            out_path=plots_dir / f"real_vs_pred_{ax}.svg",
            title=f"Real vs Previsto — {ax} ({run_id}, {eval_split}, N={len(y_true)})",
            baseline_pred_1d=full_preds["BC-00B"][:, col_idx],
        )
        generated_plots.append(p.name)

    p = plot_temporal_comparison(
        elapsed_s,
        y_true,
        {model_key: y_pred, "BC-00B": full_preds["BC-00B"]},
        plots_dir / "temporal_comparison.svg",
        title=f"Comparacao Temporal 4 Eixos — {model_key} vs Real ({run_id}, {eval_split})",
    )
    generated_plots.append(p.name)

    p = plot_residual_distributions(
        y_true,
        {model_key: y_pred, "BC-00B": full_preds["BC-00B"], "BC-00C": full_preds["BC-00C"]},
        plots_dir / "residual_distributions.svg",
        title=f"Distribuicao dos Residuos (pred - real) — {run_id} ({eval_split}, N={len(y_true)})",
    )
    generated_plots.append(p.name)

    p = plot_scatter_real_vs_pred(
        y_true,
        y_pred,
        full_metrics[model_key]["per_axis"],
        plots_dir / "scatter_real_vs_pred.svg",
        title=f"Scatter Real vs Previsto — {run_id} ({eval_split}, N={len(y_true)})",
    )
    generated_plots.append(p.name)

    for metric_key, label, fname in (
        ("mae", "MAE", "baselines_comparison_mae.svg"),
        ("rmse", "RMSE", "baselines_comparison_rmse.svg"),
        ("active_mae", "Active-MAE", "baselines_comparison_active_mae.svg"),
    ):
        p = plot_metric_comparison(
            full_metrics,
            metric_key=metric_key,
            title=f"{model_key} vs Baselines Constantes — {label} ({eval_split}, N={len(y_true)})",
            y_label=label,
            out_path=plots_dir / fname,
        )
        generated_plots.append(p.name)

    if worst_grid_path is not None:
        generated_plots.append(worst_grid_path.name)

    # Write per-sample predictions parquet (gitignored!)
    pred_rows = []
    for i in range(len(y_true)):
        pred_rows.append({
            "regime": regime,
            "baseline_id": model_key,
            "evaluation_scope": "full_split",
            "split": eval_split,
            "session_id": eval_sids[i],
            "map": eval_maps[i],
            "segment_id": eval_segs[i],
            "frame_id": eval_fids[i],
            "capture_ns": eval_caps[i],
            "y_true_throttle": np.float32(y_true[i, 0]),
            "y_true_yaw": np.float32(y_true[i, 1]),
            "y_true_pitch": np.float32(y_true[i, 2]),
            "y_true_roll": np.float32(y_true[i, 3]),
            "y_pred_throttle": np.float32(y_pred[i, 0]),
            "y_pred_yaw": np.float32(y_pred[i, 1]),
            "y_pred_pitch": np.float32(y_pred[i, 2]),
            "y_pred_roll": np.float32(y_pred[i, 3]),
        })
    pred_parquet_path = exp_dir / "predictions.parquet"
    write_predictions_parquet(pred_parquet_path, pred_rows)
    predictions_parquet_sha256 = sha256_file(pred_parquet_path)
    predictions_parquet_bytes = pred_parquet_path.stat().st_size

    # Check scientific reference goals (objective comparison, never hides negative results)
    beats_all_const_rmse: dict[str, bool] = {}
    beats_all_const_active_mae: dict[str, bool] = {}
    positive_pearson: dict[str, bool] = {}
    for ax in TARGET_ORDER:
        m_ax = full_metrics[model_key]["per_axis"][ax]
        const_rmses = [full_metrics[b]["per_axis"][ax]["rmse"] for b in ("BC-00A", "BC-00B", "BC-00C")]
        const_amaes = [full_metrics[b]["per_axis"][ax]["active_mae"] for b in ("BC-00A", "BC-00B", "BC-00C")]
        beats_all_const_rmse[ax] = bool(m_ax["rmse"] is not None and all(m_ax["rmse"] < r for r in const_rmses if r is not None))
        beats_all_const_active_mae[ax] = bool(m_ax["active_mae"] is not None and all(m_ax["active_mae"] < a for a in const_amaes if a is not None))
        positive_pearson[ax] = bool(m_ax["pearson_r"] is not None and m_ax["pearson_r"] > 0.0)

    eval_payload: dict[str, Any] = {
        "experiment_id": experiment_id,
        "primary_model_key": model_key,
        "architecture": arch_name,
        "sequence_length": seq_len,
        "normalization": normalization_meta,
        "run_id": run_id,
        "regime": regime,
        "seed": seed,
        "evaluated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "checkpoint_path": _portable_path_str(ckpt_path),
        "checkpoint_name": ckpt_path.name,
        "checkpoint_epoch": int(ckpt.get("epoch", 0)),
        "checkpoint_sha256": sha256_file(ckpt_path),
        "predictions_parquet_sha256": predictions_parquet_sha256,
        "predictions_parquet_bytes": predictions_parquet_bytes,
        "run_status": run_status,
        "promotable": promotable,
        "snapshot_id": manifest["snapshot_id"],
        "snapshot_manifest_digest": manifest["manifest_digest"],
        "eval_split": eval_split,
        "holdout_splits_locked": ["test", "ood"],
        "full_eval_samples": int(len(y_true)),
        "aligned_eval_samples": int(len(y_true_aligned)),
        "baseline_train_samples": int(len(y_train_for_baselines)),
        "exclude_train_sessions": sorted(exclude_train_sessions),
        "evaluation_contract": {
            "target_order": list(TARGET_ORDER),
            "axis_centers": AXIS_CENTERS,
            "axis_spans": AXIS_SPANS,
            "active_threshold": ACTIVE_THRESHOLD,
            "bias_definition": "prediction_minus_ground_truth",
        },
        "baseline_parameters": {
            "BC-00A": b_neutral.parameters_dict(),
            "BC-00B": b_mean.parameters_dict(),
            "BC-00C": b_median.parameters_dict(),
        },
        "full_split": full_metrics,
        "aligned_subset": aligned_metrics,
        "common_t8_aligned": common_t8_payload,
        "scientific_checks": {
            "beats_all_constant_baselines_rmse": beats_all_const_rmse,
            "beats_all_constant_baselines_active_mae": beats_all_const_active_mae,
            "positive_pearson_r": positive_pearson,
            "beats_all_constant_baselines_macro_rmse": bool(
                all(
                    full_metrics[model_key]["macro"]["macro_rmse"] < full_metrics[b]["macro"]["macro_rmse"]
                    for b in ("BC-00A", "BC-00B", "BC-00C")
                )
            ),
            "beats_all_constant_baselines_macro_active_mae": bool(
                all(
                    full_metrics[model_key]["macro"]["macro_active_mae"] < full_metrics[b]["macro"]["macro_active_mae"]
                    for b in ("BC-00A", "BC-00B", "BC-00C")
                )
            ),
        },
        "diagnostics": diagnostics,
        "activity_metrics": activity_metrics,
        "event_metrics": event_metrics,
        "plots": generated_plots,
    }

    write_json(exp_dir / "evaluation.json", eval_payload)
    write_axis_csv(exp_dir / "metrics_by_axis.csv", axis_csv_rows)
    write_session_csv(exp_dir / "metrics_by_session.csv", session_csv_rows)
    (exp_dir / "report.md").write_text(_build_eval_report_md(eval_payload), encoding="utf-8")

    # Merge validation summary into models/.../metrics.json if it exists
    model_metrics_path = model_dir / "metrics.json"
    if model_metrics_path.is_file():
        m_data = json.loads(model_metrics_path.read_text(encoding="utf-8"))
        m_data["validation_evaluation"] = {
            "evaluated_at_utc": eval_payload["evaluated_at_utc"],
            "checkpoint_name": ckpt_path.name,
            "checkpoint_epoch": eval_payload["checkpoint_epoch"],
            "eval_split": eval_split,
            "full_eval_samples": eval_payload["full_eval_samples"],
            "primary_model_key": model_key,
            "bc01_macro": full_metrics[model_key]["macro"],
            "bc01_per_axis": full_metrics[model_key]["per_axis"],
            "activity_macro": activity_metrics["macro"],
            "event_macro": event_metrics["macro"],
            "scientific_checks": eval_payload["scientific_checks"],
        }
        write_json(model_metrics_path, m_data)

    return eval_payload


__all__ = ["COMMON_ALIGNMENT_SEQ_LENGTH", "evaluate_checkpoint", "verify_predictions_parquet_integrity"]
