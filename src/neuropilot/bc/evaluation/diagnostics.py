"""Prediction diagnostics and visual error inspection helpers for Behavioral Cloning (E05-I4)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw

from neuropilot.bc.config import TARGET_ORDER
from neuropilot.bc.evaluation.metrics import ACTIVE_THRESHOLD, AXIS_CENTERS, AXIS_SPANS


def _safe_float(v: float | None) -> float | None:
    if v is None or not np.isfinite(v):
        return None
    return float(v)


def _skewness(arr: np.ndarray) -> float | None:
    if arr.size < 3:
        return None
    std = float(np.std(arr))
    if std < 1e-12:
        return None
    z = (arr - float(np.mean(arr))) / std
    return _safe_float(float(np.mean(z * z * z)))


def _lag1_autocorr_intrasegment(
    series: np.ndarray,
    session_ids: Sequence[str],
    segment_ids: Sequence[int],
    capture_ns: Sequence[int],
) -> tuple[float | None, float | None]:
    """Return (lag-1 autocorrelation, mean |delta|) computed strictly inside continuous segments."""
    grouped: dict[tuple[str, int], list[int]] = {}
    for i in range(len(series)):
        grouped.setdefault((str(session_ids[i]), int(segment_ids[i])), []).append(i)

    prev_vals: list[float] = []
    curr_vals: list[float] = []
    for key in sorted(grouped.keys()):
        idxs = sorted(grouped[key], key=lambda idx: int(capture_ns[idx]))
        for pos in range(1, len(idxs)):
            prev_vals.append(float(series[idxs[pos - 1]]))
            curr_vals.append(float(series[idxs[pos]]))

    if len(prev_vals) < 2:
        return None, None
    p = np.asarray(prev_vals, dtype=np.float64)
    c = np.asarray(curr_vals, dtype=np.float64)
    mean_abs_delta = float(np.mean(np.abs(c - p)))

    pc = p - np.mean(p)
    cc = c - np.mean(c)
    denom = float(np.sqrt(np.sum(pc * pc) * np.sum(cc * cc)))
    if denom < 1e-15:
        return None, _safe_float(mean_abs_delta)
    r = float(np.clip(np.sum(pc * cc) / denom, -1.0, 1.0))
    return _safe_float(r), _safe_float(mean_abs_delta)


def _distribution_summary(arr: np.ndarray) -> dict[str, float | None]:
    if arr.size == 0:
        return {k: None for k in ("mean", "std", "min", "p01", "p05", "p25", "p50", "p75", "p95", "p99", "max", "skew")}
    pcts = np.percentile(arr, [1, 5, 25, 50, 75, 95, 99])
    return {
        "mean": _safe_float(float(np.mean(arr))),
        "std": _safe_float(float(np.std(arr))),
        "min": _safe_float(float(np.min(arr))),
        "p01": _safe_float(float(pcts[0])),
        "p05": _safe_float(float(pcts[1])),
        "p25": _safe_float(float(pcts[2])),
        "p50": _safe_float(float(pcts[3])),
        "p75": _safe_float(float(pcts[4])),
        "p95": _safe_float(float(pcts[5])),
        "p99": _safe_float(float(pcts[6])),
        "max": _safe_float(float(np.max(arr))),
        "skew": _skewness(arr),
    }


def _optional_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return _safe_float(f)


def compute_overfitting_diagnostics(
    history: Sequence[Mapping[str, Any]] | None,
    *,
    is_weighted_loss: bool | None = None,
    action_representation: str | None = None,
) -> dict[str, Any]:
    """Compute scale-consistent train/val overfitting diagnostics (Methodological Revision v2.1).

    Strict comparability rules:
    - V1/V2.1/V3 (conventional unweighted physical SmoothL1): compares `train_loss` (or
      `train_unweighted_loss`) against `val_loss` (physical unweighted).
    - V4 (weighted physical SmoothL1): primary comparison uses `train_unweighted_loss` vs
      `val_unweighted_loss`/`val_loss`; weighted optimization space (`train_weighted_loss` vs
      `val_weighted_loss`) is reported separately when available. Never compares weighted train
      against unweighted val.
    - V5 (normalized action space, e.g. `normalized_sigmoid`/`normalized_tanh`): optimization-space
      comparison uses `train_loss` (normalized) vs `val_normalized_loss` (normalized); physical
      validation selection loss (`val_loss`) is reported separately without mixing scales.
    - Whenever a comparable pair is unavailable, ratios and differences remain `None` (never
      fabricated or computed across incompatible scales).
    """
    base: dict[str, Any] = {
        "diagnostics_revision": "2.1",
        "available": False,
        "comparable": False,
        "comparison_space": None,
        "unavailability_reason": None,
        "methodological_note": (
            "Revision v2.1 enforces strict scale equivalence between training and validation losses: "
            "V1/V2.1/V3 compare conventional physical SmoothL1, V4 compares unweighted physical "
            "SmoothL1 (with weighted optimization space reported separately), and V5 compares "
            "normalized optimization-space SmoothL1 (with physical selection val_loss reported separately)."
        ),
        "best_epoch": None,
        "best_val_loss": None,
        "train_loss_at_best_epoch": None,
        "comparable_train_loss_at_best_epoch": None,
        "comparable_val_loss_at_best_epoch": None,
        "val_minus_train_at_best_epoch": None,
        "val_over_train_at_best_epoch": None,
        "final_epoch": None,
        "final_train_loss": None,
        "final_val_loss": None,
        "comparable_train_loss_at_final_epoch": None,
        "comparable_val_loss_at_final_epoch": None,
        "val_minus_train_at_final_epoch": None,
        "val_over_train_at_final_epoch": None,
        "val_degradation_after_best": None,
        "physical_validation": None,
        "optimization_space": None,
    }
    if not history:
        base["unavailability_reason"] = "training_history_missing"
        return base

    valid_rows = [
        r for r in history
        if _optional_float(r.get("val_loss")) is not None and _optional_float(r.get("train_loss")) is not None
    ]
    if not valid_rows:
        base["unavailability_reason"] = "no_rows_with_train_and_val_loss"
        return base

    best_row = min(valid_rows, key=lambda r: float(r["val_loss"]))
    final_row = valid_rows[-1]
    best_ep = int(best_row["epoch"])
    final_ep = int(final_row["epoch"])

    b_val_phys = _optional_float(best_row.get("val_loss"))
    f_val_phys = _optional_float(final_row.get("val_loss"))
    b_tr_raw = _optional_float(best_row.get("train_loss"))
    f_tr_raw = _optional_float(final_row.get("train_loss"))
    val_deg_phys = (
        _safe_float(f_val_phys - b_val_phys)
        if (f_val_phys is not None and b_val_phys is not None)
        else None
    )

    has_val_norm = any(_optional_float(r.get("val_normalized_loss")) is not None for r in valid_rows)
    rep_str = str(action_representation) if action_representation is not None else None
    is_v5_normalized = bool(
        has_val_norm or (rep_str is not None and rep_str != "physical_sigmoid")
    )

    has_weighted_diff = any(
        _optional_float(r.get("train_weighted_loss")) is not None
        and _optional_float(r.get("train_unweighted_loss")) is not None
        and abs(float(r["train_weighted_loss"]) - float(r["train_unweighted_loss"])) > 1e-6
        for r in valid_rows
    )
    is_v4_weighted = bool((not is_v5_normalized) and (is_weighted_loss is True or has_weighted_diff))

    physical_validation = {
        "metric": "val_loss_physical_unweighted",
        "best_epoch": best_ep,
        "best_val_loss": b_val_phys,
        "final_epoch": final_ep,
        "final_val_loss": f_val_phys,
        "val_degradation_after_best": val_deg_phys,
    }

    comparable = False
    comparison_space: str | None = None
    unavail_reason: str | None = None
    c_tr_best: float | None = None
    c_va_best: float | None = None
    c_tr_final: float | None = None
    c_va_final: float | None = None
    optimization_space: dict[str, Any] | None = None

    if is_v5_normalized:
        # V5: train_loss is normalized SmoothL1; val_loss is physical SmoothL1;
        # val_normalized_loss is normalized SmoothL1 (comparable to train_loss).
        b_va_norm = _optional_float(best_row.get("val_normalized_loss"))
        f_va_norm = _optional_float(final_row.get("val_normalized_loss"))
        if b_tr_raw is not None and b_va_norm is not None and f_tr_raw is not None and f_va_norm is not None:
            comparable = True
            comparison_space = "normalized_optimization_space"
            c_tr_best, c_va_best = b_tr_raw, b_va_norm
            c_tr_final, c_va_final = f_tr_raw, f_va_norm
            optimization_space = {
                "space": "normalized_action_space",
                "train_metric": "train_loss",
                "val_metric": "val_normalized_loss",
                "train_at_best_epoch": c_tr_best,
                "val_at_best_epoch": c_va_best,
                "val_minus_train_at_best_epoch": _safe_float(c_va_best - c_tr_best),
                "val_over_train_at_best_epoch": _safe_float(c_va_best / c_tr_best) if c_tr_best > 1e-12 else None,
                "train_at_final_epoch": c_tr_final,
                "val_at_final_epoch": c_va_final,
                "val_minus_train_at_final_epoch": _safe_float(c_va_final - c_tr_final),
                "val_over_train_at_final_epoch": _safe_float(c_va_final / c_tr_final) if c_tr_final > 1e-12 else None,
                "val_degradation_after_best": _safe_float(c_va_final - c_va_best),
            }
        else:
            unavail_reason = "normalized_validation_loss_unavailable_for_v5_train_loss"
    elif is_v4_weighted:
        # V4: train_loss is weighted; primary comparable space is unweighted physical SmoothL1.
        b_tr_unw = _optional_float(best_row.get("train_unweighted_loss"))
        f_tr_unw = _optional_float(final_row.get("train_unweighted_loss"))
        b_va_unw = _optional_float(best_row.get("val_unweighted_loss")) or b_val_phys
        f_va_unw = _optional_float(final_row.get("val_unweighted_loss")) or f_val_phys

        b_tr_w = _optional_float(best_row.get("train_weighted_loss")) or b_tr_raw
        f_tr_w = _optional_float(final_row.get("train_weighted_loss")) or f_tr_raw
        b_va_w = _optional_float(best_row.get("val_weighted_loss"))
        f_va_w = _optional_float(final_row.get("val_weighted_loss"))

        if b_tr_w is not None and b_va_w is not None and f_tr_w is not None and f_va_w is not None:
            optimization_space = {
                "space": "weighted_optimization_space",
                "train_metric": "train_weighted_loss",
                "val_metric": "val_weighted_loss",
                "train_at_best_epoch": b_tr_w,
                "val_at_best_epoch": b_va_w,
                "val_minus_train_at_best_epoch": _safe_float(b_va_w - b_tr_w),
                "val_over_train_at_best_epoch": _safe_float(b_va_w / b_tr_w) if b_tr_w > 1e-12 else None,
                "train_at_final_epoch": f_tr_w,
                "val_at_final_epoch": f_va_w,
                "val_minus_train_at_final_epoch": _safe_float(f_va_w - f_tr_w),
                "val_over_train_at_final_epoch": _safe_float(f_va_w / f_tr_w) if f_tr_w > 1e-12 else None,
                "val_degradation_after_best": _safe_float(f_va_w - b_va_w),
            }

        if b_tr_unw is not None and b_va_unw is not None and f_tr_unw is not None and f_va_unw is not None:
            comparable = True
            comparison_space = "physical_unweighted"
            c_tr_best, c_va_best = b_tr_unw, b_va_unw
            c_tr_final, c_va_final = f_tr_unw, f_va_unw
        elif optimization_space is not None:
            comparable = True
            comparison_space = "weighted_optimization_space"
            c_tr_best, c_va_best = b_tr_w, b_va_w
            c_tr_final, c_va_final = f_tr_w, f_va_w
        else:
            unavail_reason = "comparable_unweighted_or_weighted_pair_unavailable_for_v4"
    else:
        # V1 / V2.1 / V3: conventional unweighted physical SmoothL1 on both train and val.
        b_tr_unw = _optional_float(best_row.get("train_unweighted_loss")) or b_tr_raw
        f_tr_unw = _optional_float(final_row.get("train_unweighted_loss")) or f_tr_raw
        if b_tr_unw is not None and b_val_phys is not None and f_tr_unw is not None and f_val_phys is not None:
            comparable = True
            comparison_space = "physical_unweighted"
            c_tr_best, c_va_best = b_tr_unw, b_val_phys
            c_tr_final, c_va_final = f_tr_unw, f_val_phys
            optimization_space = {
                "space": "physical_unweighted",
                "train_metric": "train_loss",
                "val_metric": "val_loss",
                "train_at_best_epoch": c_tr_best,
                "val_at_best_epoch": c_va_best,
                "val_minus_train_at_best_epoch": _safe_float(c_va_best - c_tr_best),
                "val_over_train_at_best_epoch": _safe_float(c_va_best / c_tr_best) if c_tr_best > 1e-12 else None,
                "train_at_final_epoch": c_tr_final,
                "val_at_final_epoch": c_va_final,
                "val_minus_train_at_final_epoch": _safe_float(c_va_final - c_tr_final),
                "val_over_train_at_final_epoch": _safe_float(c_va_final / c_tr_final) if c_tr_final > 1e-12 else None,
                "val_degradation_after_best": val_deg_phys,
            }
        else:
            unavail_reason = "missing_finite_loss_values"

    return {
        **base,
        "available": True,
        "comparable": comparable,
        "comparison_space": comparison_space,
        "unavailability_reason": unavail_reason,
        "best_epoch": best_ep,
        "best_val_loss": b_val_phys,
        "train_loss_at_best_epoch": c_tr_best if comparable else None,
        "comparable_train_loss_at_best_epoch": c_tr_best if comparable else None,
        "comparable_val_loss_at_best_epoch": c_va_best if comparable else None,
        "val_minus_train_at_best_epoch": (
            _safe_float(c_va_best - c_tr_best) if (comparable and c_va_best is not None and c_tr_best is not None) else None
        ),
        "val_over_train_at_best_epoch": (
            _safe_float(c_va_best / c_tr_best) if (comparable and c_va_best is not None and c_tr_best is not None and c_tr_best > 1e-12) else None
        ),
        "final_epoch": final_ep,
        "final_train_loss": c_tr_final if comparable else None,
        "final_val_loss": f_val_phys,
        "comparable_train_loss_at_final_epoch": c_tr_final if comparable else None,
        "comparable_val_loss_at_final_epoch": c_va_final if comparable else None,
        "val_minus_train_at_final_epoch": (
            _safe_float(c_va_final - c_tr_final) if (comparable and c_va_final is not None and c_tr_final is not None) else None
        ),
        "val_over_train_at_final_epoch": (
            _safe_float(c_va_final / c_tr_final) if (comparable and c_va_final is not None and c_tr_final is not None and c_tr_final > 1e-12) else None
        ),
        "val_degradation_after_best": val_deg_phys,
        "physical_validation": physical_validation,
        "optimization_space": optimization_space,
    }


def compute_prediction_diagnostics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    session_ids: Sequence[str],
    segment_ids: Sequence[int],
    frame_ids: Sequence[int],
    capture_ns: Sequence[int],
    history: Sequence[Mapping[str, Any]] | None = None,
    top_k_errors: int = 12,
    is_weighted_loss: bool | None = None,
    action_representation: str | None = None,
) -> dict[str, Any]:
    """Compute comprehensive BC prediction diagnostics (collapse, saturation, smoothing, transitions, overfitting)."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    n = int(yt.shape[0])

    # Precompute intrasegment step pairs for rapid-transition analysis
    grouped: dict[tuple[str, int], list[int]] = {}
    for i in range(n):
        grouped.setdefault((str(session_ids[i]), int(segment_ids[i])), []).append(i)
    step_pairs: list[tuple[int, int]] = []
    for key in sorted(grouped.keys()):
        idxs = sorted(grouped[key], key=lambda idx: int(capture_ns[idx]))
        for pos in range(1, len(idxs)):
            step_pairs.append((idxs[pos - 1], idxs[pos]))

    per_axis: dict[str, Any] = {}
    for col_idx, axis in enumerate(TARGET_ORDER):
        t = yt[:, col_idx]
        p = yp[:, col_idx]
        diff = p - t
        abs_err = np.abs(diff)
        center = AXIS_CENTERS[axis]

        t_std = float(np.std(t)) if n else 0.0
        p_std = float(np.std(p)) if n else 0.0
        std_ratio = _safe_float(p_std / t_std) if t_std > 1e-12 else None

        near_true_mean_frac = _safe_float(float(np.mean(np.abs(p - float(np.mean(t))) <= 0.05))) if n else None
        true_neutral_frac = _safe_float(float(np.mean(np.abs(t - center) <= ACTIVE_THRESHOLD))) if n else None
        pred_neutral_frac = _safe_float(float(np.mean(np.abs(p - center) <= ACTIVE_THRESHOLD))) if n else None

        if axis == "throttle":
            sat_low_true = float(np.mean(t <= 0.05)) if n else 0.0
            sat_high_true = float(np.mean(t >= 0.95)) if n else 0.0
            sat_low_pred = float(np.mean(p <= 0.05)) if n else 0.0
            sat_high_pred = float(np.mean(p >= 0.95)) if n else 0.0
        else:
            sat_low_true = float(np.mean(t <= -0.95)) if n else 0.0
            sat_high_true = float(np.mean(t >= 0.95)) if n else 0.0
            sat_low_pred = float(np.mean(p <= -0.95)) if n else 0.0
            sat_high_pred = float(np.mean(p >= 0.95)) if n else 0.0

        active_mask = np.abs(t - center) > ACTIVE_THRESHOLD
        pos_active = (t - center) > ACTIVE_THRESHOLD
        neg_active = (t - center) < -ACTIVE_THRESHOLD

        active_amp_ratio: float | None = None
        if np.any(active_mask):
            t_mag = float(np.mean(np.abs(t[active_mask] - center)))
            p_mag = float(np.mean(np.abs(p[active_mask] - center)))
            active_amp_ratio = _safe_float(p_mag / t_mag) if t_mag > 1e-12 else None

        pos_active_mae = _safe_float(float(np.mean(abs_err[pos_active]))) if np.any(pos_active) else None
        neg_active_mae = _safe_float(float(np.mean(abs_err[neg_active]))) if np.any(neg_active) else None
        pos_active_bias = _safe_float(float(np.mean(diff[pos_active]))) if np.any(pos_active) else None
        neg_active_bias = _safe_float(float(np.mean(diff[neg_active]))) if np.any(neg_active) else None

        true_ac1, true_mean_step = _lag1_autocorr_intrasegment(t, session_ids, segment_ids, capture_ns)
        pred_ac1, pred_mean_step = _lag1_autocorr_intrasegment(p, session_ids, segment_ids, capture_ns)
        smoothness_ratio = (
            _safe_float(pred_mean_step / true_mean_step)
            if pred_mean_step is not None and true_mean_step is not None and true_mean_step > 1e-12
            else None
        )

        # Rapid transition errors: top 10% largest |delta y_true| intrasegment
        rapid_transition_mae: float | None = None
        rapid_transition_count = 0
        rapid_transition_threshold: float | None = None
        if step_pairs:
            deltas = np.asarray([abs(float(t[c]) - float(t[pr])) for pr, c in step_pairs], dtype=np.float64)
            thr = float(np.percentile(deltas, 90))
            rapid_transition_threshold = _safe_float(thr)
            rapid_curr = [c for (pr, c), d in zip(step_pairs, deltas) if d >= max(thr, 1e-6)]
            rapid_transition_count = len(rapid_curr)
            if rapid_curr:
                rapid_transition_mae = _safe_float(float(np.mean(abs_err[rapid_curr])))

        per_axis[axis] = {
            "true_distribution": _distribution_summary(t),
            "pred_distribution": _distribution_summary(p),
            "residual_distribution": _distribution_summary(diff),
            "pred_to_true_std_ratio": std_ratio,
            "pred_near_true_mean_frac": near_true_mean_frac,
            "true_neutral_frac": true_neutral_frac,
            "pred_neutral_frac": pred_neutral_frac,
            "saturation_true_low_frac": _safe_float(sat_low_true),
            "saturation_true_high_frac": _safe_float(sat_high_true),
            "saturation_pred_low_frac": _safe_float(sat_low_pred),
            "saturation_pred_high_frac": _safe_float(sat_high_pred),
            "active_amplitude_ratio_pred_over_true": active_amp_ratio,
            "positive_active_count": int(np.sum(pos_active)),
            "negative_active_count": int(np.sum(neg_active)),
            "positive_active_mae": pos_active_mae,
            "negative_active_mae": neg_active_mae,
            "positive_active_bias": pos_active_bias,
            "negative_active_bias": neg_active_bias,
            "true_lag1_autocorr": true_ac1,
            "pred_lag1_autocorr": pred_ac1,
            "true_mean_abs_step": true_mean_step,
            "pred_mean_abs_step": pred_mean_step,
            "step_smoothness_ratio_pred_over_true": smoothness_ratio,
            "rapid_transition_threshold": rapid_transition_threshold,
            "rapid_transition_count": rapid_transition_count,
            "rapid_transition_mae": rapid_transition_mae,
            "collapse_flag_low_std": bool(std_ratio is not None and std_ratio < 0.25),
        }

    # Overfitting / train-vs-val gap analysis from history (strictly scale-consistent)
    overfitting = compute_overfitting_diagnostics(
        history,
        is_weighted_loss=is_weighted_loss,
        action_representation=action_representation,
    )

    # Top-K worst samples ranked by range-normalized mean absolute error across the 4 axes
    spans = np.asarray([AXIS_SPANS[a] for a in TARGET_ORDER], dtype=np.float64)
    norm_abs = np.abs(yp - yt) / spans[None, :]
    sample_scores = np.mean(norm_abs, axis=1) if n else np.empty((0,), dtype=np.float64)
    worst_indices = np.argsort(-sample_scores)[: max(0, int(top_k_errors))]
    t0_by_session: dict[str, int] = {}
    for i in range(n):
        sid = str(session_ids[i])
        ts = int(capture_ns[i])
        if sid not in t0_by_session or ts < t0_by_session[sid]:
            t0_by_session[sid] = ts
    top_errors: list[dict[str, Any]] = []
    for rank, idx in enumerate(worst_indices.tolist(), start=1):
        sid = str(session_ids[idx])
        t0_ns = t0_by_session[sid]
        axis_errs = {ax: round(float(abs(yp[idx, j] - yt[idx, j])), 4) for j, ax in enumerate(TARGET_ORDER)}
        dominant_axis = max(TARGET_ORDER, key=lambda ax: abs(yp[idx, TARGET_ORDER.index(ax)] - yt[idx, TARGET_ORDER.index(ax)]) / AXIS_SPANS[ax])
        top_errors.append({
            "rank": rank,
            "sample_index": int(idx),
            "session_id": sid,
            "segment_id": int(segment_ids[idx]),
            "frame_id": int(frame_ids[idx]),
            "capture_ns": int(capture_ns[idx]),
            "elapsed_s": round((int(capture_ns[idx]) - t0_ns) / 1e9, 3),
            "mean_normalized_abs_error": round(float(sample_scores[idx]), 4),
            "dominant_axis": dominant_axis,
            "y_true": {ax: round(float(yt[idx, j]), 4) for j, ax in enumerate(TARGET_ORDER)},
            "y_pred": {ax: round(float(yp[idx, j]), 4) for j, ax in enumerate(TARGET_ORDER)},
            "abs_error": axis_errs,
        })

    return {
        "per_axis": per_axis,
        "overfitting": overfitting,
        "top_errors": top_errors,
    }


def save_worst_errors_contact_sheet(
    dataset: Any,
    top_errors: Sequence[Mapping[str, Any]],
    out_path: Path,
    *,
    cols: int = 3,
) -> Path | None:
    """Save a visual PNG contact sheet of the highest-error validation samples for human inspection.

    Distinguishes visual observation from automated inference: renders raw RGB frames with
    ground-truth vs predicted command overlays without generating any automatic behavior labels.
    """
    if not top_errors:
        return None
    items = list(top_errors[:12])
    n = len(items)
    rows = (n + cols - 1) // cols

    sample_rgb = dataset.get_raw_rgb_frame(int(items[0]["sample_index"]))
    fh, fw = int(sample_rgb.shape[0]), int(sample_rgb.shape[1])
    pad = 12
    caption_h = 54
    cell_w = fw + pad
    cell_h = fh + caption_h + pad
    header_h = 34

    canvas = Image.new("RGB", (cols * cell_w + pad, header_h + rows * cell_h + pad), color=(18, 22, 28))
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (pad, 10),
        "BC-01 Validation — Top Worst-Error Samples (Visual Inspection Only; No Auto Labels)",
        fill=(226, 232, 240),
    )

    for pos, item in enumerate(items):
        r, c = divmod(pos, cols)
        x0 = pad + c * cell_w
        y0 = header_h + r * cell_h
        rgb = dataset.get_raw_rgb_frame(int(item["sample_index"]))
        img = Image.fromarray(rgb, mode="RGB")
        canvas.paste(img, (x0, y0))

        yt = item["y_true"]
        yp = item["y_pred"]
        l1 = f"#{item['rank']} f={item['frame_id']} t={item['elapsed_s']:.2f}s ({item['dominant_axis']})"
        l2 = f"R: T{yt['throttle']:.2f} Y{yt['yaw']:+.2f} P{yt['pitch']:+.2f} R{yt['roll']:+.2f}"
        l3 = f"P: T{yp['throttle']:.2f} Y{yp['yaw']:+.2f} P{yp['pitch']:+.2f} R{yp['roll']:+.2f}"
        draw.text((x0, y0 + fh + 4), l1, fill=(250, 204, 21))
        draw.text((x0, y0 + fh + 20), l2, fill=(148, 163, 184))
        draw.text((x0, y0 + fh + 36), l3, fill=(96, 165, 250))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path, format="PNG")
    return out_path


__all__ = [
    "compute_overfitting_diagnostics",
    "compute_prediction_diagnostics",
    "save_worst_errors_contact_sheet",
]
