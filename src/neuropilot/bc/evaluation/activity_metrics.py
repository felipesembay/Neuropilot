"""Contextual activity, direction/intensity, throttle-band, and natural-piloting metrics (E05-I5/I6).

Implements Sections 12.1, 12.2, and 12.4 of the E05-I5/I6 protocol:
- Activity confusion matrix, Precision, Recall, F1, False Activation Rate (FPR), False Negative Rate (FNR)
  using the contractual threshold `|action - center| > 0.05` (with explicit statistical-reference note
  for throttle, plus separate throttle power-band and transition metrics).
- Direction accuracy on true-active and both-active subsets, intensity error, extreme-movement error,
  and spurious activations during naturally neutral periods — always reporting denominators and None for
  undefined cases.
- Natural piloting preservation: real vs predicted activity rates, amplitude distributions, direction
  balance, neutral interval durations, 3x3 state transition matrices, 4x4 cross-axis correlations,
  intrasegment autocorrelations, and temporal variability.
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from neuropilot.bc.config import TARGET_ORDER
from neuropilot.bc.evaluation.metrics import ACTIVE_THRESHOLD, AXIS_CENTERS

ACTIVITY_METRICS_VERSION: str = "2.0"

# Extreme movement thresholds: >= 50% of half-span away from center
# (|a| >= 0.50 on bipolar [-1, 1] axes; |throttle - 0.5| >= 0.25 on [0, 1]).
EXTREME_DEVIATION_THRESHOLDS: dict[str, float] = {
    "throttle": 0.25,
    "yaw": 0.50,
    "pitch": 0.50,
    "roll": 0.50,
}

# Separate physical power bands for throttle in [0, 1] (beyond the statistical center 0.5 reference).
THROTTLE_POWER_BANDS: tuple[tuple[str, float, float, bool], ...] = (
    ("idle_low_0.00_0.25", 0.0, 0.25, False),
    ("low_mid_0.25_0.45", 0.25, 0.45, False),
    ("center_band_0.45_0.55", 0.45, 0.55, True),
    ("mid_high_0.55_0.75", 0.55, 0.75, True),
    ("high_power_0.75_1.00", 0.75, 1.00, True),
)

THROTTLE_TRANSITION_THRESHOLD: float = 0.05
STATE_NAMES: tuple[str, ...] = ("negative", "neutral", "positive")


def _safe_float(val: float | None) -> float | None:
    if val is None or not np.isfinite(val):
        return None
    return float(val)


def _safe_ratio(num: int | float, den: int | float) -> float | None:
    if den <= 0:
        return None
    return _safe_float(float(num) / float(den))


def _group_segment_indices(
    n: int,
    session_ids: Sequence[str] | None,
    segment_ids: Sequence[int] | None,
    capture_ns: Sequence[int] | None,
) -> list[list[int]]:
    """Group sample indices by (session_id, segment_id) sorted strictly by capture_ns."""
    if n == 0:
        return []
    if session_ids is None or segment_ids is None:
        idxs = list(range(n))
        if capture_ns is not None:
            idxs.sort(key=lambda i: int(capture_ns[i]))
        return [idxs]

    grouped: dict[tuple[str, int], list[int]] = {}
    for i in range(n):
        grouped.setdefault((str(session_ids[i]), int(segment_ids[i])), []).append(i)
    ordered_segments: list[list[int]] = []
    for key in sorted(grouped.keys()):
        idxs = grouped[key]
        if capture_ns is not None:
            idxs = sorted(idxs, key=lambda i: int(capture_ns[i]))
        ordered_segments.append(idxs)
    return ordered_segments


def _quantiles_summary(arr: np.ndarray) -> dict[str, Any]:
    if arr.size == 0:
        return {
            "count": 0,
            "mean": None,
            "std": None,
            "p25": None,
            "p50": None,
            "p75": None,
            "p90": None,
            "p95": None,
            "p99": None,
            "max": None,
        }
    p25, p50, p75, p90, p95, p99 = np.percentile(arr, [25, 50, 75, 90, 95, 99])
    return {
        "count": int(arr.size),
        "mean": _safe_float(float(np.mean(arr))),
        "std": _safe_float(float(np.std(arr))),
        "p25": _safe_float(float(p25)),
        "p50": _safe_float(float(p50)),
        "p75": _safe_float(float(p75)),
        "p90": _safe_float(float(p90)),
        "p95": _safe_float(float(p95)),
        "p99": _safe_float(float(p99)),
        "max": _safe_float(float(np.max(arr))),
    }


def _extract_neutral_run_durations_ms(
    series: np.ndarray,
    *,
    center: float,
    active_threshold: float,
    segments: list[list[int]],
    capture_ns: Sequence[int] | None,
    nominal_dt_ms: float = 50.0,
) -> list[float]:
    durations: list[float] = []
    for idxs in segments:
        in_run = False
        run_start_pos = 0
        for pos, sample_i in enumerate(idxs):
            is_neutral = abs(float(series[sample_i]) - center) <= active_threshold
            if is_neutral and not in_run:
                in_run = True
                run_start_pos = pos
            elif not is_neutral and in_run:
                end_pos = pos - 1
                if capture_ns is not None:
                    dt_ms = (int(capture_ns[idxs[end_pos]]) - int(capture_ns[idxs[run_start_pos]])) / 1e6 + nominal_dt_ms
                else:
                    dt_ms = (end_pos - run_start_pos + 1) * nominal_dt_ms
                durations.append(float(dt_ms))
                in_run = False
        if in_run:
            end_pos = len(idxs) - 1
            if capture_ns is not None:
                dt_ms = (int(capture_ns[idxs[end_pos]]) - int(capture_ns[idxs[run_start_pos]])) / 1e6 + nominal_dt_ms
            else:
                dt_ms = (end_pos - run_start_pos + 1) * nominal_dt_ms
            durations.append(float(dt_ms))
    return durations


def _state_indices(series: np.ndarray, *, center: float, active_threshold: float) -> np.ndarray:
    """Map values to discrete states: 0=negative, 1=neutral, 2=positive."""
    dev = series - center
    states = np.ones(series.shape, dtype=np.int64)
    states[dev < -active_threshold] = 0
    states[dev > active_threshold] = 2
    return states


def _transition_matrix(states: np.ndarray, segments: list[list[int]]) -> tuple[np.ndarray, np.ndarray]:
    counts = np.zeros((3, 3), dtype=np.int64)
    for idxs in segments:
        for pos in range(1, len(idxs)):
            s0 = int(states[idxs[pos - 1]])
            s1 = int(states[idxs[pos]])
            counts[s0, s1] += 1
    probs = np.zeros((3, 3), dtype=np.float64)
    row_sums = counts.sum(axis=1)
    for r in range(3):
        if row_sums[r] > 0:
            probs[r] = counts[r] / float(row_sums[r])
    return counts, probs


def _lag_autocorr_intrasegment(
    series: np.ndarray,
    segments: list[list[int]],
    lag: int,
) -> float | None:
    prev_vals: list[float] = []
    curr_vals: list[float] = []
    for idxs in segments:
        if len(idxs) <= lag:
            continue
        for pos in range(lag, len(idxs)):
            prev_vals.append(float(series[idxs[pos - lag]]))
            curr_vals.append(float(series[idxs[pos]]))
    if len(prev_vals) < 2:
        return None
    p = np.asarray(prev_vals, dtype=np.float64)
    c = np.asarray(curr_vals, dtype=np.float64)
    pc = p - np.mean(p)
    cc = c - np.mean(c)
    denom = float(np.sqrt(np.sum(pc * pc) * np.sum(cc * cc)))
    if denom < 1e-15:
        return None
    return _safe_float(float(np.clip(np.sum(pc * cc) / denom, -1.0, 1.0)))


def _step_variability_intrasegment(series: np.ndarray, segments: list[list[int]]) -> dict[str, float | None]:
    deltas: list[float] = []
    for idxs in segments:
        for pos in range(1, len(idxs)):
            deltas.append(float(series[idxs[pos]]) - float(series[idxs[pos - 1]]))
    if not deltas:
        return {"n_steps": 0, "mean_abs_delta": None, "std_delta": None, "p95_abs_delta": None}
    arr = np.asarray(deltas, dtype=np.float64)
    abs_arr = np.abs(arr)
    return {
        "n_steps": int(arr.size),
        "mean_abs_delta": _safe_float(float(np.mean(abs_arr))),
        "std_delta": _safe_float(float(np.std(arr))),
        "p95_abs_delta": _safe_float(float(np.percentile(abs_arr, 95))),
    }


def _compute_throttle_power_and_transitions(
    y_true_t: np.ndarray,
    y_pred_t: np.ndarray,
    segments: list[list[int]],
) -> dict[str, Any]:
    """Evaluate throttle across physical power bands and intrasegment transitions."""
    n = int(y_true_t.size)
    bands: dict[str, Any] = {}
    for idx_b, (name, lo, hi, inclusive_hi) in enumerate(THROTTLE_POWER_BANDS):
        if idx_b == 0:
            mask = (y_true_t >= lo) & (y_true_t < hi)
        elif name == "center_band_0.45_0.55":
            mask = (y_true_t >= lo) & (y_true_t <= hi)
        elif name == "mid_high_0.55_0.75":
            mask = (y_true_t > lo) & (y_true_t <= hi)
        elif name == "high_power_0.75_1.00":
            mask = (y_true_t > lo) & (y_true_t <= hi + 1e-9)
        else:
            mask = (y_true_t >= lo) & (y_true_t <= hi if inclusive_hi else y_true_t < hi)

        cnt = int(np.sum(mask))
        if cnt == 0:
            bands[name] = {
                "range": [lo, hi],
                "count": 0,
                "fraction": 0.0 if n > 0 else None,
                "mae": None,
                "rmse": None,
                "bias": None,
                "true_mean": None,
                "pred_mean": None,
            }
        else:
            diff = y_pred_t[mask] - y_true_t[mask]
            bands[name] = {
                "range": [lo, hi],
                "count": cnt,
                "fraction": _safe_ratio(cnt, n),
                "mae": _safe_float(float(np.mean(np.abs(diff)))),
                "rmse": _safe_float(float(np.sqrt(np.mean(diff * diff)))),
                "bias": _safe_float(float(np.mean(diff))),
                "true_mean": _safe_float(float(np.mean(y_true_t[mask]))),
                "pred_mean": _safe_float(float(np.mean(y_pred_t[mask]))),
            }

    # Intrasegment throttle transitions
    true_deltas: list[float] = []
    pred_deltas: list[float] = []
    abs_err_curr: list[float] = []
    for idxs in segments:
        for pos in range(1, len(idxs)):
            i0, i1 = idxs[pos - 1], idxs[pos]
            true_deltas.append(float(y_true_t[i1] - y_true_t[i0]))
            pred_deltas.append(float(y_pred_t[i1] - y_pred_t[i0]))
            abs_err_curr.append(abs(float(y_pred_t[i1] - y_true_t[i1])))

    transitions: dict[str, Any] = {}
    if true_deltas:
        td = np.asarray(true_deltas, dtype=np.float64)
        pd = np.asarray(pred_deltas, dtype=np.float64)
        ae = np.asarray(abs_err_curr, dtype=np.float64)
        for tname, tmask in (
            ("rising", td > THROTTLE_TRANSITION_THRESHOLD),
            ("falling", td < -THROTTLE_TRANSITION_THRESHOLD),
            ("steady", np.abs(td) <= THROTTLE_TRANSITION_THRESHOLD),
        ):
            cnt = int(np.sum(tmask))
            if cnt == 0:
                transitions[tname] = {
                    "count": 0,
                    "fraction": 0.0,
                    "mae": None,
                    "delta_mae": None,
                    "delta_direction_accuracy": None,
                }
            else:
                dir_ok = np.sign(pd[tmask]) == np.sign(td[tmask])
                transitions[tname] = {
                    "count": cnt,
                    "fraction": _safe_ratio(cnt, len(td)),
                    "mae": _safe_float(float(np.mean(ae[tmask]))),
                    "delta_mae": _safe_float(float(np.mean(np.abs(pd[tmask] - td[tmask])))),
                    "delta_direction_accuracy": (
                        _safe_float(float(np.mean(dir_ok))) if tname != "steady" else None
                    ),
                }
    else:
        for tname in ("rising", "falling", "steady"):
            transitions[tname] = {
                "count": 0,
                "fraction": None,
                "mae": None,
                "delta_mae": None,
                "delta_direction_accuracy": None,
            }

    return {
        "note": (
            "Throttle center 0.5 is a statistical reference, not physical zero power. "
            "Power bands and intrasegment transitions characterize throttle control directly."
        ),
        "power_bands": bands,
        "transitions": transitions,
        "transition_threshold": THROTTLE_TRANSITION_THRESHOLD,
    }


def compute_axis_activity_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    axis: str,
    *,
    active_threshold: float = ACTIVE_THRESHOLD,
    segments: list[list[int]] | None = None,
    capture_ns: Sequence[int] | None = None,
    nominal_dt_ms: float = 50.0,
) -> dict[str, Any]:
    """Compute contextual activity, direction/intensity, and natural-piloting stats for one axis."""
    if axis not in AXIS_CENTERS:
        raise ValueError(f"Unknown axis {axis!r}; expected one of {TARGET_ORDER}.")
    yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch for axis '{axis}': {yt.shape} vs {yp.shape}.")
    n = int(yt.size)
    center = AXIS_CENTERS[axis]
    extreme_thr = EXTREME_DEVIATION_THRESHOLDS[axis]
    segs = segments if segments is not None else ([list(range(n))] if n > 0 else [])

    true_dev = yt - center
    pred_dev = yp - center
    true_abs = np.abs(true_dev)
    pred_abs = np.abs(pred_dev)

    true_active = true_abs > active_threshold
    pred_active = pred_abs > active_threshold
    true_neutral = ~true_active
    pred_neutral = ~pred_active

    tp = int(np.sum(true_active & pred_active))
    fp = int(np.sum(true_neutral & pred_active))
    fn = int(np.sum(true_active & pred_neutral))
    tn = int(np.sum(true_neutral & pred_neutral))

    precision_den = tp + fp
    recall_den = tp + fn
    f1_den = 2 * tp + fp + fn
    far_den = fp + tn
    fnr_den = tp + fn

    precision = _safe_ratio(tp, precision_den)
    recall = _safe_ratio(tp, recall_den)
    # Direct confusion-matrix F1 = 2*TP / (2*TP + FP + FN):
    # - TP=0 and FN>0 -> F1=0.0 (never None)
    # - TP=0 and FP>0 -> F1=0.0 (never None)
    # - TP=FP=FN=0 -> F1=None (truly undefined)
    # Precision undefined (TP+FP=0) does NOT propagate to F1 when FN>0.
    f1 = _safe_ratio(2 * tp, f1_den)
    far = _safe_ratio(fp, far_den)  # False Activation Rate (FPR)
    fnr = _safe_ratio(fn, fnr_den)  # False Negative Rate

    true_active_rate = _safe_ratio(tp + fn, n)
    pred_active_rate = _safe_ratio(tp + fp, n)
    active_rate_ratio = (
        _safe_float(pred_active_rate / true_active_rate)
        if (true_active_rate is not None and pred_active_rate is not None and true_active_rate > 1e-12)
        else None
    )

    # 12.2 Direction & Intensity
    true_sign = np.sign(true_dev)
    pred_sign = np.sign(pred_dev)
    both_active_mask = true_active & pred_active
    fp_mask = true_neutral & pred_active
    extreme_mask = true_abs >= extreme_thr

    n_true_active = tp + fn
    n_both_active = tp
    n_extreme = int(np.sum(extreme_mask))

    dir_acc_true_active = (
        _safe_float(float(np.mean(pred_sign[true_active] == true_sign[true_active])))
        if n_true_active > 0
        else None
    )
    dir_acc_both_active = (
        _safe_float(float(np.mean(pred_sign[both_active_mask] == true_sign[both_active_mask])))
        if n_both_active > 0
        else None
    )
    intensity_err_true_active = pred_abs[true_active] - true_abs[true_active] if n_true_active > 0 else np.empty(0)
    intensity_mae_true_active = (
        _safe_float(float(np.mean(np.abs(intensity_err_true_active)))) if n_true_active > 0 else None
    )
    intensity_bias_true_active = (
        _safe_float(float(np.mean(intensity_err_true_active))) if n_true_active > 0 else None
    )
    intensity_err_both = pred_abs[both_active_mask] - true_abs[both_active_mask] if n_both_active > 0 else np.empty(0)
    intensity_mae_both_active = (
        _safe_float(float(np.mean(np.abs(intensity_err_both)))) if n_both_active > 0 else None
    )
    intensity_bias_both_active = (
        _safe_float(float(np.mean(intensity_err_both))) if n_both_active > 0 else None
    )

    diff = yp - yt
    abs_diff = np.abs(diff)
    extreme_mae = _safe_float(float(np.mean(abs_diff[extreme_mask]))) if n_extreme > 0 else None
    extreme_rmse = _safe_float(float(np.sqrt(np.mean(diff[extreme_mask] ** 2)))) if n_extreme > 0 else None
    extreme_intensity_mae = (
        _safe_float(float(np.mean(np.abs(pred_abs[extreme_mask] - true_abs[extreme_mask]))))
        if n_extreme > 0
        else None
    )
    extreme_dir_acc = (
        _safe_float(float(np.mean(pred_sign[extreme_mask] == true_sign[extreme_mask])))
        if n_extreme > 0
        else None
    )

    spurious_mean_intensity = (
        _safe_float(float(np.mean(pred_abs[fp_mask]))) if fp > 0 else None
    )
    neutral_mae = _safe_float(float(np.mean(abs_diff[true_neutral]))) if (fp + tn) > 0 else None

    # 12.4 Natural piloting preservation (per axis)
    true_states = _state_indices(yt, center=center, active_threshold=active_threshold)
    pred_states = _state_indices(yp, center=center, active_threshold=active_threshold)
    true_tc, true_tp = _transition_matrix(true_states, segs)
    pred_tc, pred_tp = _transition_matrix(pred_states, segs)
    transition_l1 = _safe_float(float(np.mean(np.abs(pred_tp - true_tp))))

    true_neut_runs = _extract_neutral_run_durations_ms(
        yt, center=center, active_threshold=active_threshold, segments=segs, capture_ns=capture_ns, nominal_dt_ms=nominal_dt_ms
    )
    pred_neut_runs = _extract_neutral_run_durations_ms(
        yp, center=center, active_threshold=active_threshold, segments=segs, capture_ns=capture_ns, nominal_dt_ms=nominal_dt_ms
    )

    def _dir_dist(states: np.ndarray) -> dict[str, Any]:
        cnt_neg = int(np.sum(states == 0))
        cnt_neu = int(np.sum(states == 1))
        cnt_pos = int(np.sum(states == 2))
        return {
            "negative_count": cnt_neg,
            "neutral_count": cnt_neu,
            "positive_count": cnt_pos,
            "negative_fraction": _safe_ratio(cnt_neg, n),
            "neutral_fraction": _safe_ratio(cnt_neu, n),
            "positive_fraction": _safe_ratio(cnt_pos, n),
            "positive_share_of_active": _safe_ratio(cnt_pos, cnt_pos + cnt_neg),
        }

    return {
        "axis": axis,
        "center": center,
        "active_threshold": float(active_threshold),
        "activity_definition_note": (
            "statistical_center_reference_not_zero_power"
            if axis == "throttle"
            else "abs_action_gt_threshold"
        ),
        "n_samples": n,
        "confusion_matrix": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        "denominators": {
            "n_samples": n,
            "true_active": n_true_active,
            "true_neutral": far_den,
            "pred_active": precision_den,
            "pred_neutral": fn + tn,
            "precision_denominator": precision_den,
            "recall_denominator": recall_den,
            "f1_denominator": f1_den,
            "far_denominator": far_den,
            "fnr_denominator": fnr_den,
            "both_active": n_both_active,
            "extreme_movements": n_extreme,
        },
        "true_active_rate": true_active_rate,
        "pred_active_rate": pred_active_rate,
        "active_rate_diff": (
            _safe_float(pred_active_rate - true_active_rate)
            if (true_active_rate is not None and pred_active_rate is not None)
            else None
        ),
        "active_rate_ratio": active_rate_ratio,
        "active_precision": precision,
        "active_recall": recall,
        "active_f1": f1,
        "false_activation_rate": far,
        "false_negative_rate": fnr,
        "direction_and_intensity": {
            "direction_accuracy_on_true_active": dir_acc_true_active,
            "direction_accuracy_on_true_active_den": n_true_active,
            "direction_accuracy_on_both_active": dir_acc_both_active,
            "direction_accuracy_on_both_active_den": n_both_active,
            "intensity_mae_on_true_active": intensity_mae_true_active,
            "intensity_bias_on_true_active": intensity_bias_true_active,
            "intensity_mae_on_both_active": intensity_mae_both_active,
            "intensity_bias_on_both_active": intensity_bias_both_active,
            "extreme_threshold": extreme_thr,
            "extreme_count": n_extreme,
            "extreme_mae": extreme_mae,
            "extreme_rmse": extreme_rmse,
            "extreme_intensity_mae": extreme_intensity_mae,
            "extreme_direction_accuracy": extreme_dir_acc,
            "spurious_activation_count": fp,
            "spurious_activation_rate": far,
            "spurious_activation_mean_intensity": spurious_mean_intensity,
            "neutral_mae": neutral_mae,
        },
        "natural_piloting": {
            "true_amplitude_all": _quantiles_summary(true_abs),
            "pred_amplitude_all": _quantiles_summary(pred_abs),
            "true_amplitude_active": _quantiles_summary(true_abs[true_active]),
            "pred_amplitude_active": _quantiles_summary(pred_abs[pred_active]),
            "true_direction_distribution": _dir_dist(true_states),
            "pred_direction_distribution": _dir_dist(pred_states),
            "true_neutral_interval_ms": _quantiles_summary(np.asarray(true_neut_runs, dtype=np.float64)),
            "pred_neutral_interval_ms": _quantiles_summary(np.asarray(pred_neut_runs, dtype=np.float64)),
            "state_names": list(STATE_NAMES),
            "true_state_transitions_counts": true_tc.tolist(),
            "pred_state_transitions_counts": pred_tc.tolist(),
            "true_state_transitions_probs": np.round(true_tp, 6).tolist(),
            "pred_state_transitions_probs": np.round(pred_tp, 6).tolist(),
            "state_transition_l1_distance": transition_l1,
            "true_autocorr": {f"lag_{k}": _lag_autocorr_intrasegment(yt, segs, k) for k in (1, 2, 5)},
            "pred_autocorr": {f"lag_{k}": _lag_autocorr_intrasegment(yp, segs, k) for k in (1, 2, 5)},
            "true_temporal_variability": _step_variability_intrasegment(yt, segs),
            "pred_temporal_variability": _step_variability_intrasegment(yp, segs),
        },
    }


def _cross_axis_correlation_matrix(arr: np.ndarray) -> dict[str, dict[str, float | None]]:
    matrix: dict[str, dict[str, float | None]] = {}
    n = int(arr.shape[0])
    for i, ax_i in enumerate(TARGET_ORDER):
        matrix[ax_i] = {}
        xi = arr[:, i]
        xi_c = xi - np.mean(xi) if n else xi
        var_i = float(np.sum(xi_c * xi_c)) if n else 0.0
        for j, ax_j in enumerate(TARGET_ORDER):
            if i == j:
                matrix[ax_i][ax_j] = 1.0 if (n >= 2 and var_i > 1e-15) else None
                continue
            xj = arr[:, j]
            xj_c = xj - np.mean(xj) if n else xj
            var_j = float(np.sum(xj_c * xj_c)) if n else 0.0
            if n < 2 or var_i <= 1e-15 or var_j <= 1e-15:
                matrix[ax_i][ax_j] = None
            else:
                r = float(np.clip(np.sum(xi_c * xj_c) / np.sqrt(var_i * var_j), -1.0, 1.0))
                matrix[ax_i][ax_j] = _safe_float(r)
    return matrix


def compute_activity_and_natural_piloting_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    session_ids: Sequence[str] | None = None,
    segment_ids: Sequence[int] | None = None,
    capture_ns: Sequence[int] | None = None,
    active_threshold: float = ACTIVE_THRESHOLD,
    nominal_dt_ms: float = 50.0,
) -> dict[str, Any]:
    """Compute full Section 12.1, 12.2, and 12.4 evaluation payload across all 4 axes."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.ndim != 2 or yt.shape[1] != 4 or yp.shape != yt.shape:
        raise ValueError(f"Expected (N, 4) arrays, got y_true={yt.shape}, y_pred={yp.shape}.")
    n = int(yt.shape[0])
    segs = _group_segment_indices(n, session_ids, segment_ids, capture_ns)

    per_axis: dict[str, Any] = {}
    for col_idx, ax in enumerate(TARGET_ORDER):
        per_axis[ax] = compute_axis_activity_metrics(
            yt[:, col_idx],
            yp[:, col_idx],
            ax,
            active_threshold=active_threshold,
            segments=segs,
            capture_ns=capture_ns,
            nominal_dt_ms=nominal_dt_ms,
        )

    throttle_bands = _compute_throttle_power_and_transitions(yt[:, 0], yp[:, 0], segs)

    true_corr = _cross_axis_correlation_matrix(yt)
    pred_corr = _cross_axis_correlation_matrix(yp)
    offdiag_diffs: list[float] = []
    for i, a in enumerate(TARGET_ORDER):
        for j, b in enumerate(TARGET_ORDER):
            if i < j and true_corr[a][b] is not None and pred_corr[a][b] is not None:
                offdiag_diffs.append(abs(float(pred_corr[a][b]) - float(true_corr[a][b])))
    corr_mae = _safe_float(float(np.mean(offdiag_diffs))) if offdiag_diffs else None

    def _macro_audit(axes: Sequence[str], getter) -> tuple[float | None, list[str], list[str]]:
        included: list[str] = []
        excluded: list[str] = []
        vals: list[float] = []
        for ax_name in axes:
            v = getter(per_axis[ax_name])
            if v is not None and np.isfinite(v):
                included.append(ax_name)
                vals.append(float(v))
            else:
                excluded.append(ax_name)
        mean_v = float(sum(vals) / len(vals)) if vals else None
        return mean_v, included, excluded

    m_prec, m_prec_inc, m_prec_exc = _macro_audit(TARGET_ORDER, lambda d: d["active_precision"])
    m_rec, m_rec_inc, m_rec_exc = _macro_audit(TARGET_ORDER, lambda d: d["active_recall"])
    m_f1, m_f1_inc, m_f1_exc = _macro_audit(TARGET_ORDER, lambda d: d["active_f1"])
    m_far, m_far_inc, m_far_exc = _macro_audit(TARGET_ORDER, lambda d: d["false_activation_rate"])
    m_fnr, m_fnr_inc, m_fnr_exc = _macro_audit(TARGET_ORDER, lambda d: d["false_negative_rate"])
    bip_f1, bip_inc, bip_exc = _macro_audit(("yaw", "pitch", "roll"), lambda d: d["active_f1"])
    pr_f1, pr_inc, pr_exc = _macro_audit(("pitch", "roll"), lambda d: d["active_f1"])
    m_dir_ta, m_dir_ta_inc, _ = _macro_audit(
        TARGET_ORDER, lambda d: d["direction_and_intensity"]["direction_accuracy_on_true_active"]
    )
    m_dir_ba, m_dir_ba_inc, _ = _macro_audit(
        TARGET_ORDER, lambda d: d["direction_and_intensity"]["direction_accuracy_on_both_active"]
    )
    m_int_ta, m_int_ta_inc, _ = _macro_audit(
        TARGET_ORDER, lambda d: d["direction_and_intensity"]["intensity_mae_on_true_active"]
    )

    macro = {
        "metrics_version": ACTIVITY_METRICS_VERSION,
        "n_samples": n,
        "undefined_policy": (
            "F1 = 2*TP / (2*TP + FP + FN); F1=0.0 when TP=0 and (FN>0 or FP>0); "
            "F1=None only when TP=FP=FN=0. Precision=None when TP+FP=0; Recall=None when TP+FN=0. "
            "Macro averages include all axes with defined finite values and report axes_included/axes_excluded."
        ),
        "macro_active_precision": m_prec,
        "macro_active_precision_axes_included": m_prec_inc,
        "macro_active_precision_axes_excluded": m_prec_exc,
        "macro_active_recall": m_rec,
        "macro_active_recall_axes_included": m_rec_inc,
        "macro_active_recall_axes_excluded": m_rec_exc,
        "macro_active_f1": m_f1,
        "macro_active_f1_axes_included": m_f1_inc,
        "macro_active_f1_axes_excluded": m_f1_exc,
        "macro_active_f1_n_axes": len(m_f1_inc),
        "macro_false_activation_rate": m_far,
        "macro_false_activation_rate_axes_included": m_far_inc,
        "macro_false_negative_rate": m_fnr,
        "macro_false_negative_rate_axes_included": m_fnr_inc,
        "bipolar_axes_active_f1": bip_f1,
        "bipolar_axes_active_f1_axes_included": bip_inc,
        "bipolar_axes_active_f1_axes_excluded": bip_exc,
        "bipolar_axes_active_f1_n_axes": len(bip_inc),
        "pitch_roll_active_f1": pr_f1,
        "pitch_roll_active_f1_axes_included": pr_inc,
        "pitch_roll_active_f1_axes_excluded": pr_exc,
        "pitch_roll_active_f1_n_axes": len(pr_inc),
        "macro_direction_accuracy_on_true_active": m_dir_ta,
        "macro_direction_accuracy_on_true_active_n_axes": len(m_dir_ta_inc),
        "macro_direction_accuracy_on_both_active": m_dir_ba,
        "macro_direction_accuracy_on_both_active_n_axes": len(m_dir_ba_inc),
        "macro_intensity_mae_on_true_active": m_int_ta,
        "macro_intensity_mae_on_true_active_n_axes": len(m_int_ta_inc),
    }

    return {
        "metrics_version": ACTIVITY_METRICS_VERSION,
        "active_threshold": float(active_threshold),
        "n_samples": n,
        "per_axis": per_axis,
        "macro": macro,
        "throttle_power_analysis": throttle_bands,
        "cross_axis_correlations": {
            "true": true_corr,
            "pred": pred_corr,
            "off_diagonal_mae": corr_mae,
        },
    }


__all__ = [
    "ACTIVITY_METRICS_VERSION",
    "EXTREME_DEVIATION_THRESHOLDS",
    "STATE_NAMES",
    "THROTTLE_POWER_BANDS",
    "THROTTLE_TRANSITION_THRESHOLD",
    "compute_activity_and_natural_piloting_metrics",
    "compute_axis_activity_metrics",
]
