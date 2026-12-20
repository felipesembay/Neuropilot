"""Reusable Behavioral Cloning evaluation metrics and holdout protection (E05-I3+).

Designed to be reused without duplication by statistical baselines (BC-00) and all future
neural architectures (BC-01..BC-05).
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

from neuropilot.bc.config import TARGET_ORDER

AXIS_CENTERS: dict[str, float] = {
    "throttle": 0.5,
    "yaw": 0.0,
    "pitch": 0.0,
    "roll": 0.0,
}
AXIS_SPANS: dict[str, float] = {
    "throttle": 1.0,  # [0, 1]
    "yaw": 2.0,       # [-1, 1]
    "pitch": 2.0,     # [-1, 1]
    "roll": 2.0,      # [-1, 1]
}
ACTIVE_THRESHOLD: float = 0.05
HOLDOUT_SPLITS: frozenset[str] = frozenset({"test", "ood"})


class HoldoutProtectedError(PermissionError):
    """Raised when attempting to evaluate locked holdout splits (test/ood) without explicit unlock."""


def enforce_split_access(split: str, *, allow_holdout_eval: bool = False) -> None:
    """Block accidental evaluation on locked holdout splits (test, ood) before E05-I7."""
    if split in HOLDOUT_SPLITS and not allow_holdout_eval:
        raise HoldoutProtectedError(
            f"Split '{split}' is locked as holdout until final evaluation (E05-I7). "
            "Use 'val' for development/comparison, or pass allow_holdout_eval=True only when authorized."
        )


def _safe_float(val: float | None) -> float | None:
    if val is None or not np.isfinite(val):
        return None
    return float(val)


def _mean_or_none(values: Sequence[float | None]) -> float | None:
    valid = [float(v) for v in values if v is not None and np.isfinite(v)]
    if not valid:
        return None
    return float(sum(valid) / len(valid))


def compute_axis_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    axis: str,
    *,
    active_threshold: float = ACTIVE_THRESHOLD,
) -> dict[str, Any]:
    """Compute full regression, bias, correlation, activity-conditioned, and range-normalized metrics.

    Formulas (with N = len(y_true), center c_a = 0.5 for throttle else 0.0, span S_a = 1.0 or 2.0):
    - MAE = (1/N) * sum(|y_pred - y_true|)
    - MSE = (1/N) * sum((y_pred - y_true)^2)
    - RMSE = sqrt(MSE)
    - Bias = (1/N) * sum(y_pred - y_true)   [prediction minus ground truth]
    - R^2 = 1 - sum((y_pred - y_true)^2) / sum((y_true - mean(y_true))^2)  (None if SS_tot == 0 or N < 2)
    - Pearson r = cov(y_true, y_pred) / (std(y_true) * std(y_pred))  (None if std == 0 or N < 2)
    - Active mask: |y_true - c_a| > active_threshold (0.05)
    - Neutral mask: |y_true - c_a| <= active_threshold (0.05)
    - Direction Agreement: mean(sign(y_pred - c_a) == sign(y_true - c_a)), overall and on active subset
    - Range-normalized: NMAE = MAE / S_a, NRMSE = RMSE / S_a, Active-NMAE = Active-MAE / S_a, etc.
    """
    if axis not in AXIS_CENTERS:
        raise ValueError(f"Unknown axis {axis!r}; expected one of {TARGET_ORDER}.")

    yt = np.asarray(y_true, dtype=np.float64).reshape(-1)
    yp = np.asarray(y_pred, dtype=np.float64).reshape(-1)
    if yt.shape != yp.shape:
        raise ValueError(f"Shape mismatch for axis '{axis}': y_true={yt.shape} vs y_pred={yp.shape}.")
    if yt.size > 0 and (not np.isfinite(yt).all() or not np.isfinite(yp).all()):
        raise ValueError(f"Non-finite values detected in evaluation arrays for axis '{axis}'.")

    n = int(yt.size)
    center = AXIS_CENTERS[axis]
    span = AXIS_SPANS[axis]

    if n == 0:
        return {
            "axis": axis,
            "center": center,
            "span": span,
            "active_threshold": active_threshold,
            "n_samples": 0,
            "mae": None,
            "mse": None,
            "rmse": None,
            "bias": None,
            "r2": None,
            "pearson_r": None,
            "active_count": 0,
            "active_fraction": None,
            "active_mae": None,
            "active_rmse": None,
            "neutral_count": 0,
            "neutral_fraction": None,
            "neutral_mae": None,
            "direction_agreement": None,
            "direction_agreement_active": None,
            "nmae": None,
            "nrmse": None,
            "active_nmae": None,
            "active_nrmse": None,
            "neutral_nmae": None,
        }

    diff = yp - yt  # prediction minus ground truth
    abs_diff = np.abs(diff)
    sq_diff = diff * diff

    mae = float(np.mean(abs_diff))
    mse = float(np.mean(sq_diff))
    rmse = float(np.sqrt(mse))
    bias = float(np.mean(diff))

    # R^2: undefined if N < 2 or ground truth has zero variance.
    yt_centered = yt - np.mean(yt)
    ss_tot = float(np.sum(yt_centered * yt_centered))
    ss_res = float(np.sum(sq_diff))
    r2: float | None = None
    if n >= 2 and ss_tot > 1e-15:
        r2 = float(1.0 - ss_res / ss_tot)

    # Pearson r: undefined (None, NEVER 0.0) if either series is constant or N < 2.
    yp_centered = yp - np.mean(yp)
    var_t = float(np.sum(yt_centered * yt_centered))
    var_p = float(np.sum(yp_centered * yp_centered))
    pearson_r: float | None = None
    if n >= 2 and var_t > 1e-15 and var_p > 1e-15:
        corr = float(np.sum(yt_centered * yp_centered) / np.sqrt(var_t * var_p))
        pearson_r = float(np.clip(corr, -1.0, 1.0))

    # Activity masks relative to axis center
    active_mask = np.abs(yt - center) > active_threshold
    neutral_mask = ~active_mask
    active_count = int(np.sum(active_mask))
    neutral_count = int(np.sum(neutral_mask))

    active_mae: float | None = float(np.mean(abs_diff[active_mask])) if active_count > 0 else None
    active_rmse: float | None = float(np.sqrt(np.mean(sq_diff[active_mask]))) if active_count > 0 else None
    neutral_mae: float | None = float(np.mean(abs_diff[neutral_mask])) if neutral_count > 0 else None

    # Direction agreement relative to axis center (sign(0) == 0, >0 == +1, <0 == -1)
    true_sign = np.sign(yt - center)
    pred_sign = np.sign(yp - center)
    sign_match = true_sign == pred_sign
    dir_agree = float(np.mean(sign_match))
    dir_agree_active: float | None = (
        float(np.mean(sign_match[active_mask])) if active_count > 0 else None
    )

    return {
        "axis": axis,
        "center": center,
        "span": span,
        "active_threshold": active_threshold,
        "n_samples": n,
        "mae": _safe_float(mae),
        "mse": _safe_float(mse),
        "rmse": _safe_float(rmse),
        "bias": _safe_float(bias),
        "r2": _safe_float(r2),
        "pearson_r": _safe_float(pearson_r),
        "active_count": active_count,
        "active_fraction": _safe_float(active_count / n),
        "active_mae": _safe_float(active_mae),
        "active_rmse": _safe_float(active_rmse),
        "neutral_count": neutral_count,
        "neutral_fraction": _safe_float(neutral_count / n),
        "neutral_mae": _safe_float(neutral_mae),
        "direction_agreement": _safe_float(dir_agree),
        "direction_agreement_active": _safe_float(dir_agree_active),
        "nmae": _safe_float(mae / span),
        "nrmse": _safe_float(rmse / span),
        "active_nmae": _safe_float(active_mae / span) if active_mae is not None else None,
        "active_nrmse": _safe_float(active_rmse / span) if active_rmse is not None else None,
        "neutral_nmae": _safe_float(neutral_mae / span) if neutral_mae is not None else None,
    }


def _evaluate_array_pair(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    active_threshold: float = ACTIVE_THRESHOLD,
) -> dict[str, Any]:
    per_axis: dict[str, dict[str, Any]] = {}
    for col_idx, axis in enumerate(TARGET_ORDER):
        per_axis[axis] = compute_axis_metrics(
            y_true[:, col_idx],
            y_pred[:, col_idx],
            axis,
            active_threshold=active_threshold,
        )

    macro = {
        "n_samples": int(y_true.shape[0]),
        "macro_mae": _mean_or_none([per_axis[a]["mae"] for a in TARGET_ORDER]),
        "macro_mse": _mean_or_none([per_axis[a]["mse"] for a in TARGET_ORDER]),
        "macro_rmse": _mean_or_none([per_axis[a]["rmse"] for a in TARGET_ORDER]),
        "macro_nmae": _mean_or_none([per_axis[a]["nmae"] for a in TARGET_ORDER]),
        "macro_nrmse": _mean_or_none([per_axis[a]["nrmse"] for a in TARGET_ORDER]),
        "macro_active_mae": _mean_or_none([per_axis[a]["active_mae"] for a in TARGET_ORDER]),
        "macro_active_rmse": _mean_or_none([per_axis[a]["active_rmse"] for a in TARGET_ORDER]),
        "macro_active_nmae": _mean_or_none([per_axis[a]["active_nmae"] for a in TARGET_ORDER]),
        "macro_active_nrmse": _mean_or_none([per_axis[a]["active_nrmse"] for a in TARGET_ORDER]),
        "macro_neutral_mae": _mean_or_none([per_axis[a]["neutral_mae"] for a in TARGET_ORDER]),
        "macro_direction_agreement_active": _mean_or_none(
            [per_axis[a]["direction_agreement_active"] for a in TARGET_ORDER]
        ),
    }
    return {"per_axis": per_axis, "macro": macro}


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    session_ids: Sequence[str] | None = None,
    maps: Sequence[str] | None = None,
    active_threshold: float = ACTIVE_THRESHOLD,
) -> dict[str, Any]:
    """Evaluate 4-axis predictions globally, per-axis, per-session, and per-map.

    Parameters
    ----------
    y_true, y_pred:
        Arrays of shape `(N, 4)` in exact order `[throttle, yaw, pitch, roll]`.
    session_ids:
        Optional sequence of length `N` for per-session breakdown.
    maps:
        Optional sequence of length `N` for per-map breakdown.
    """
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.ndim != 2 or yt.shape[1] != 4:
        raise ValueError(f"y_true must have shape (N, 4), got {yt.shape}.")
    if yp.shape != yt.shape:
        raise ValueError(f"y_pred shape {yp.shape} does not match y_true shape {yt.shape}.")

    n = int(yt.shape[0])
    result = _evaluate_array_pair(yt, yp, active_threshold=active_threshold)

    by_session: dict[str, Any] = {}
    if session_ids is not None:
        if len(session_ids) != n:
            raise ValueError(f"session_ids length {len(session_ids)} != N={n}.")
        s_arr = np.asarray(list(session_ids), dtype=object)
        for sid in sorted(set(session_ids)):
            mask = s_arr == sid
            by_session[str(sid)] = _evaluate_array_pair(
                yt[mask], yp[mask], active_threshold=active_threshold
            )

    by_map: dict[str, Any] = {}
    if maps is not None:
        if len(maps) != n:
            raise ValueError(f"maps length {len(maps)} != N={n}.")
        m_arr = np.asarray(list(maps), dtype=object)
        for mname in sorted(set(maps)):
            mask = m_arr == mname
            by_map[str(mname)] = _evaluate_array_pair(
                yt[mask], yp[mask], active_threshold=active_threshold
            )

    result["by_session"] = by_session
    result["by_map"] = by_map
    return result
