"""Temporal activity-episode detection and one-to-one event matching metrics (E05-I5/I6, v2.0).

Metrics v2.0 audit fixes (E05-I6.1):
1. Event F1 uses direct episode-count formula `2 * matched / (2 * matched + spurious + missed)`
   (`= 2 * matched / (n_pred + n_true)`):
   - If `matched == 0` and `missed > 0` (or `spurious > 0`), `event_f1 = 0.0` (never `None`).
   - `event_f1 = None` ONLY when `n_true == 0` and `n_pred == 0`.
   - `event_precision = None` when `n_pred == 0`, `event_recall = None` when `n_true == 0`,
     without propagating precision's indefiniteness to `event_f1`.
2. Primary one-to-one association (`matching_mode="onset_tolerance"`, default ±150 ms) enforces
   strict onset proximity `|pred.start_ns - true.start_ns| <= tol_ns` within the same
   `(session_id, segment_id)` and direction, guaranteeing without artificial clipping that every
   matched pair's Action Onset Delay lies within `[-tolerance_ms, +tolerance_ms]`.
3. Interval-overlap matching (`matching_mode="interval_overlap"`) is preserved ONLY as a clearly
   labeled, separate diagnostic block (`interval_overlap_diagnostic`) and is never mixed into
   primary ±150 ms onset-matched Event F1 or Action Onset Delay.
4. Macro averages report `axes_included`, `axes_excluded`, `n_axes`, and `undefined_policy`.

This tolerance is strictly an evaluation metric parameter and NEVER shifts training targets.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Sequence

import numpy as np

from neuropilot.bc.config import TARGET_ORDER
from neuropilot.bc.evaluation.metrics import ACTIVE_THRESHOLD, AXIS_CENTERS

EVENT_METRICS_VERSION: str = "2.0"
DEFAULT_EVENT_TOLERANCE_MS: float = 150.0
SENSITIVITY_TOLERANCES_MS: tuple[float, ...] = (50.0, 100.0, 150.0, 250.0, 350.0)
SUPPORTED_MATCHING_MODES: tuple[str, ...] = ("onset_tolerance", "interval_overlap")


@dataclass(frozen=True)
class CommandEpisode:
    """One contiguous directional active-command episode inside a single continuous segment."""

    episode_id: int
    session_id: str
    segment_id: int
    axis: str
    start_sample_idx: int
    end_sample_idx: int
    start_ns: int
    end_ns: int
    duration_frames: int
    duration_ms: float
    direction: int  # +1 or -1 relative to axis center
    max_intensity: float
    mean_intensity: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _safe_float(val: float | None) -> float | None:
    if val is None or not np.isfinite(val):
        return None
    return float(val)


def _safe_ratio(num: int | float, den: int | float) -> float | None:
    if den <= 0:
        return None
    return _safe_float(float(num) / float(den))


def _summary_stats(vals: Sequence[float]) -> dict[str, Any]:
    if not vals:
        return {
            "count": 0,
            "mean": None,
            "std": None,
            "median": None,
            "p95": None,
            "min": None,
            "max": None,
        }
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "count": int(arr.size),
        "mean": _safe_float(float(np.mean(arr))),
        "std": _safe_float(float(np.std(arr))),
        "median": _safe_float(float(np.median(arr))),
        "p95": _safe_float(float(np.percentile(arr, 95))),
        "min": _safe_float(float(np.min(arr))),
        "max": _safe_float(float(np.max(arr))),
    }


def extract_axis_episodes(
    values: np.ndarray,
    *,
    axis: str,
    session_ids: Sequence[str],
    segment_ids: Sequence[int],
    capture_ns: Sequence[int],
    active_threshold: float = ACTIVE_THRESHOLD,
    nominal_dt_ms: float = 50.0,
) -> list[CommandEpisode]:
    """Extract contiguous directional active episodes strictly inside continuous segments."""
    if axis not in AXIS_CENTERS:
        raise ValueError(f"Unknown axis {axis!r}; expected one of {TARGET_ORDER}.")
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    n = int(arr.size)
    if n == 0:
        return []
    center = AXIS_CENTERS[axis]

    grouped: dict[tuple[str, int], list[int]] = {}
    for i in range(n):
        grouped.setdefault((str(session_ids[i]), int(segment_ids[i])), []).append(i)

    episodes: list[CommandEpisode] = []
    ep_counter = 0

    for sid, seg_id in sorted(grouped.keys()):
        idxs = sorted(grouped[(sid, seg_id)], key=lambda i: int(capture_ns[i]))
        cur_indices: list[int] = []
        cur_dir = 0

        def _flush() -> None:
            nonlocal ep_counter, cur_indices, cur_dir
            if not cur_indices:
                return
            devs = np.abs(arr[cur_indices] - center)
            s_ns = int(capture_ns[cur_indices[0]])
            e_ns = int(capture_ns[cur_indices[-1]])
            dur_ms = (e_ns - s_ns) / 1e6 + float(nominal_dt_ms)
            episodes.append(
                CommandEpisode(
                    episode_id=ep_counter,
                    session_id=sid,
                    segment_id=seg_id,
                    axis=axis,
                    start_sample_idx=int(cur_indices[0]),
                    end_sample_idx=int(cur_indices[-1]),
                    start_ns=s_ns,
                    end_ns=e_ns,
                    duration_frames=len(cur_indices),
                    duration_ms=float(dur_ms),
                    direction=int(cur_dir),
                    max_intensity=float(np.max(devs)),
                    mean_intensity=float(np.mean(devs)),
                )
            )
            ep_counter += 1
            cur_indices = []
            cur_dir = 0

        for sample_i in idxs:
            dev = float(arr[sample_i]) - center
            if abs(dev) > active_threshold:
                d = 1 if dev > 0.0 else -1
                if cur_dir == 0:
                    cur_dir = d
                    cur_indices = [sample_i]
                elif d == cur_dir:
                    cur_indices.append(sample_i)
                else:
                    # Direct sign reversal without intermediate neutral frame starts a new episode.
                    _flush()
                    cur_dir = d
                    cur_indices = [sample_i]
            else:
                _flush()
        _flush()

    return episodes


def _interval_iou_ms(
    a_start_ns: int,
    a_end_ns: int,
    b_start_ns: int,
    b_end_ns: int,
    nominal_dt_ns: int,
) -> float:
    a0, a1 = a_start_ns, a_end_ns + nominal_dt_ns
    b0, b1 = b_start_ns, b_end_ns + nominal_dt_ns
    inter = max(0, min(a1, b1) - max(a0, b0))
    union = max(1, max(a1, b1) - min(a0, b0))
    return float(inter) / float(union)


def match_episodes_one_to_one(
    true_episodes: Sequence[CommandEpisode],
    pred_episodes: Sequence[CommandEpisode],
    *,
    tolerance_ms: float = DEFAULT_EVENT_TOLERANCE_MS,
    require_same_direction: bool = True,
    matching_mode: str = "onset_tolerance",
    nominal_dt_ms: float = 50.0,
) -> dict[str, Any]:
    """Match true and predicted episodes strictly one-to-one within each `(session_id, segment_id)`.

    Modes
    -----
    - `"onset_tolerance"` (primary default): eligible iff `|p.start_ns - g.start_ns| <= tol_ns`.
      Ranked by `(onset_abs_ns, -iou, g.episode_id, p.episode_id)`. Guarantees every matched pair
      has `|onset_delay_ms| <= tolerance_ms` without any artificial clipping.
    - `"interval_overlap"` (separate diagnostic): eligible iff `p.start_ns <= g.end_ns + tol_ns`
      and `p.end_ns >= g.start_ns - tol_ns`. Ranked by `(-iou, onset_abs_ns, g.episode_id, p.episode_id)`.
      Long sustained episodes can match with `|onset_delay_ms| > tolerance_ms`, so this mode is
      never conflated with primary onset-tolerance metrics.
    """
    if matching_mode not in SUPPORTED_MATCHING_MODES:
        raise ValueError(
            f"Unsupported matching_mode={matching_mode!r}; expected one of {SUPPORTED_MATCHING_MODES}."
        )
    if tolerance_ms < 0:
        raise ValueError(f"tolerance_ms must be >= 0, got {tolerance_ms!r}.")

    tol_ns = int(round(float(tolerance_ms) * 1e6))
    dt_ns = int(round(float(nominal_dt_ms) * 1e6))

    true_by_seg: dict[tuple[str, int], list[CommandEpisode]] = {}
    pred_by_seg: dict[tuple[str, int], list[CommandEpisode]] = {}
    for ep in true_episodes:
        true_by_seg.setdefault((ep.session_id, ep.segment_id), []).append(ep)
    for ep in pred_episodes:
        pred_by_seg.setdefault((ep.session_id, ep.segment_id), []).append(ep)

    matched_pairs: list[tuple[CommandEpisode, CommandEpisode, float]] = []
    matched_true_ids: set[int] = set()
    matched_pred_ids: set[int] = set()

    all_keys = sorted(set(true_by_seg.keys()) | set(pred_by_seg.keys()))
    for seg_key in all_keys:
        g_list = true_by_seg.get(seg_key, [])
        p_list = pred_by_seg.get(seg_key, [])
        candidates: list[tuple[Any, ...]] = []
        for g in g_list:
            for p in p_list:
                if require_same_direction and p.direction != g.direction:
                    continue
                onset_abs_ns = abs(p.start_ns - g.start_ns)
                iou = _interval_iou_ms(g.start_ns, g.end_ns, p.start_ns, p.end_ns, dt_ns)
                if matching_mode == "onset_tolerance":
                    if onset_abs_ns <= tol_ns:
                        candidates.append((onset_abs_ns, -iou, g.episode_id, p.episode_id, g, p, iou))
                else:
                    if p.start_ns <= g.end_ns + tol_ns and p.end_ns >= g.start_ns - tol_ns:
                        candidates.append((-iou, onset_abs_ns, g.episode_id, p.episode_id, g, p, iou))
        candidates.sort(key=lambda item: (item[0], item[1], item[2], item[3]))
        for item in candidates:
            gid, pid, g, p, iou = item[2], item[3], item[4], item[5], item[6]
            if gid in matched_true_ids or pid in matched_pred_ids:
                continue
            matched_true_ids.add(gid)
            matched_pred_ids.add(pid)
            matched_pairs.append((g, p, float(iou)))

    n_true = len(true_episodes)
    n_pred = len(pred_episodes)
    n_matched = len(matched_pairs)
    n_missed = n_true - n_matched
    n_spurious = n_pred - n_matched
    f1_den = 2 * n_matched + n_spurious + n_missed  # == n_pred + n_true

    precision = _safe_ratio(n_matched, n_pred)
    recall = _safe_ratio(n_matched, n_true)
    # Direct episode-count F1 = 2*matched / (2*matched + spurious + missed):
    # - matched=0 and (missed>0 or spurious>0) -> 0.0 (never None)
    # - n_true == n_pred == 0 -> None (truly undefined)
    f1 = _safe_ratio(2 * n_matched, f1_den)

    onset_delays_ms: list[float] = []
    duration_errors_ms: list[float] = []
    max_intensity_errors: list[float] = []
    direction_matches = 0
    n_delayed = 0
    n_anticipated = 0
    n_exact_onset = 0

    for g, p, _iou in matched_pairs:
        delay_ms = (p.start_ns - g.start_ns) / 1e6
        if matching_mode == "onset_tolerance" and abs(delay_ms) > float(tolerance_ms) + 1e-6:
            raise AssertionError(
                f"Invariant violated: matched onset delay {delay_ms:.3f} ms exceeds ±{tolerance_ms} ms."
            )
        onset_delays_ms.append(delay_ms)
        if delay_ms > 1e-6:
            n_delayed += 1
        elif delay_ms < -1e-6:
            n_anticipated += 1
        else:
            n_exact_onset += 1
        duration_errors_ms.append(p.duration_ms - g.duration_ms)
        max_intensity_errors.append(p.max_intensity - g.max_intensity)
        if p.direction == g.direction:
            direction_matches += 1

    max_abs_onset_ms = _safe_float(float(np.max(np.abs(onset_delays_ms)))) if onset_delays_ms else None
    within_tol = (
        True
        if (max_abs_onset_ms is None)
        else bool(max_abs_onset_ms <= float(tolerance_ms) + 1e-6)
    )

    return {
        "matching_mode": matching_mode,
        "tolerance_ms": float(tolerance_ms),
        "require_same_direction": bool(require_same_direction),
        "n_true_episodes": n_true,
        "n_pred_episodes": n_pred,
        "matched_episodes": n_matched,
        "missed_episodes": n_missed,
        "spurious_episodes": n_spurious,
        "denominators": {
            "precision_denominator": n_pred,
            "recall_denominator": n_true,
            "f1_denominator": f1_den,
        },
        "event_precision": precision,
        "event_recall": recall,
        "event_f1": f1,
        "matched_direction_agreement": _safe_ratio(direction_matches, n_matched),
        "onset_delay_ms": {
            "definition": (
                "pred_start_ms_minus_true_start_ms on onset-matched pairs within ±tolerance_ms "
                "(positive=delay, negative=anticipation, zero=exact)"
                if matching_mode == "onset_tolerance"
                else "pred_start_ms_minus_true_start_ms on interval-overlap diagnostic pairs (unbounded by onset tolerance)"
            ),
            **_summary_stats(onset_delays_ms),
            "mean_abs_ms": _safe_float(float(np.mean(np.abs(onset_delays_ms)))) if onset_delays_ms else None,
            "max_abs_ms": max_abs_onset_ms,
            "within_onset_tolerance": within_tol,
            "n_delayed": n_delayed,
            "n_anticipated": n_anticipated,
            "n_exact": n_exact_onset,
            "n_missed_true_episodes": n_missed,
        },
        "duration_error_ms": {
            "definition": "pred_duration_ms_minus_true_duration_ms",
            **_summary_stats(duration_errors_ms),
            "mae_ms": _safe_float(float(np.mean(np.abs(duration_errors_ms)))) if duration_errors_ms else None,
        },
        "max_intensity_error": {
            "definition": "pred_max_intensity_minus_true_max_intensity",
            **_summary_stats(max_intensity_errors),
            "mae": _safe_float(float(np.mean(np.abs(max_intensity_errors)))) if max_intensity_errors else None,
        },
    }


def evaluate_temporal_events(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    session_ids: Sequence[str],
    segment_ids: Sequence[int],
    capture_ns: Sequence[int],
    active_threshold: float = ACTIVE_THRESHOLD,
    tolerance_ms: float = DEFAULT_EVENT_TOLERANCE_MS,
    sensitivity_tolerances_ms: Sequence[float] = SENSITIVITY_TOLERANCES_MS,
    nominal_dt_ms: float = 50.0,
) -> dict[str, Any]:
    """Evaluate temporal command episodes across all 4 axes with strict onset-tolerance matching."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    if yt.ndim != 2 or yt.shape[1] != 4 or yp.shape != yt.shape:
        raise ValueError(f"Expected (N, 4) arrays, got y_true={yt.shape}, y_pred={yp.shape}.")
    n = int(yt.shape[0])
    if len(session_ids) != n or len(segment_ids) != n or len(capture_ns) != n:
        raise ValueError("Metadata lengths (session_ids, segment_ids, capture_ns) must match N.")

    per_axis: dict[str, Any] = {}
    for col_idx, ax in enumerate(TARGET_ORDER):
        true_eps = extract_axis_episodes(
            yt[:, col_idx],
            axis=ax,
            session_ids=session_ids,
            segment_ids=segment_ids,
            capture_ns=capture_ns,
            active_threshold=active_threshold,
            nominal_dt_ms=nominal_dt_ms,
        )
        pred_eps = extract_axis_episodes(
            yp[:, col_idx],
            axis=ax,
            session_ids=session_ids,
            segment_ids=segment_ids,
            capture_ns=capture_ns,
            active_threshold=active_threshold,
            nominal_dt_ms=nominal_dt_ms,
        )
        # Primary: strict ±tolerance_ms onset matching + same direction
        primary = match_episodes_one_to_one(
            true_eps,
            pred_eps,
            tolerance_ms=tolerance_ms,
            require_same_direction=True,
            matching_mode="onset_tolerance",
            nominal_dt_ms=nominal_dt_ms,
        )
        any_dir = match_episodes_one_to_one(
            true_eps,
            pred_eps,
            tolerance_ms=tolerance_ms,
            require_same_direction=False,
            matching_mode="onset_tolerance",
            nominal_dt_ms=nominal_dt_ms,
        )
        # Separate diagnostic: interval-overlap matching (explicitly isolated from onset delay!)
        overlap_diag = match_episodes_one_to_one(
            true_eps,
            pred_eps,
            tolerance_ms=tolerance_ms,
            require_same_direction=True,
            matching_mode="interval_overlap",
            nominal_dt_ms=nominal_dt_ms,
        )
        sensitivity: dict[str, Any] = {}
        for tol in sensitivity_tolerances_ms:
            m = match_episodes_one_to_one(
                true_eps,
                pred_eps,
                tolerance_ms=float(tol),
                require_same_direction=True,
                matching_mode="onset_tolerance",
                nominal_dt_ms=nominal_dt_ms,
            )
            sensitivity[f"{int(round(tol))}ms"] = {
                "event_precision": m["event_precision"],
                "event_recall": m["event_recall"],
                "event_f1": m["event_f1"],
                "matched_episodes": m["matched_episodes"],
                "missed_episodes": m["missed_episodes"],
                "spurious_episodes": m["spurious_episodes"],
                "onset_delay_mean_ms": m["onset_delay_ms"]["mean"],
                "onset_delay_max_abs_ms": m["onset_delay_ms"]["max_abs_ms"],
            }

        per_axis[ax] = {
            **primary,
            "direction_agnostic_matching": {
                "matching_mode": "onset_tolerance",
                "matched_episodes": any_dir["matched_episodes"],
                "event_precision": any_dir["event_precision"],
                "event_recall": any_dir["event_recall"],
                "event_f1": any_dir["event_f1"],
                "matched_direction_agreement": any_dir["matched_direction_agreement"],
            },
            "interval_overlap_diagnostic": {
                "matching_mode": "interval_overlap",
                "tolerance_ms": float(tolerance_ms),
                "matched_episodes": overlap_diag["matched_episodes"],
                "missed_episodes": overlap_diag["missed_episodes"],
                "spurious_episodes": overlap_diag["spurious_episodes"],
                "event_precision": overlap_diag["event_precision"],
                "event_recall": overlap_diag["event_recall"],
                "event_f1": overlap_diag["event_f1"],
                "onset_delay_mean_ms": overlap_diag["onset_delay_ms"]["mean"],
                "onset_delay_max_abs_ms": overlap_diag["onset_delay_ms"]["max_abs_ms"],
            },
            "true_episode_duration_ms": _summary_stats([ep.duration_ms for ep in true_eps]),
            "pred_episode_duration_ms": _summary_stats([ep.duration_ms for ep in pred_eps]),
            "true_episode_max_intensity": _summary_stats([ep.max_intensity for ep in true_eps]),
            "pred_episode_max_intensity": _summary_stats([ep.max_intensity for ep in pred_eps]),
            "sensitivity_by_tolerance_ms": sensitivity,
        }

    def _macro_audit(axes: Sequence[str], key: str) -> tuple[float | None, list[str], list[str]]:
        included: list[str] = []
        excluded: list[str] = []
        vals: list[float] = []
        for ax_name in axes:
            v = per_axis[ax_name].get(key)
            if v is not None and np.isfinite(v):
                included.append(ax_name)
                vals.append(float(v))
            else:
                excluded.append(ax_name)
        return (float(sum(vals) / len(vals)) if vals else None), included, excluded

    m_prec, m_prec_inc, m_prec_exc = _macro_audit(TARGET_ORDER, "event_precision")
    m_rec, m_rec_inc, m_rec_exc = _macro_audit(TARGET_ORDER, "event_recall")
    m_f1, m_f1_inc, m_f1_exc = _macro_audit(TARGET_ORDER, "event_f1")
    bip_f1, bip_inc, bip_exc = _macro_audit(("yaw", "pitch", "roll"), "event_f1")
    pr_f1, pr_inc, pr_exc = _macro_audit(("pitch", "roll"), "event_f1")

    macro = {
        "metrics_version": EVENT_METRICS_VERSION,
        "undefined_policy": (
            "Event F1 = 2*matched / (2*matched + spurious + missed); F1=0.0 when matched=0 and "
            "(missed>0 or spurious>0); F1=None only when n_true=n_pred=0. "
            "Macro averages report included/excluded axes explicitly."
        ),
        "macro_event_precision": m_prec,
        "macro_event_precision_axes_included": m_prec_inc,
        "macro_event_precision_axes_excluded": m_prec_exc,
        "macro_event_recall": m_rec,
        "macro_event_recall_axes_included": m_rec_inc,
        "macro_event_recall_axes_excluded": m_rec_exc,
        "macro_event_f1": m_f1,
        "macro_event_f1_axes_included": m_f1_inc,
        "macro_event_f1_axes_excluded": m_f1_exc,
        "macro_event_f1_n_axes": len(m_f1_inc),
        "bipolar_axes_event_f1": bip_f1,
        "bipolar_axes_event_f1_axes_included": bip_inc,
        "bipolar_axes_event_f1_axes_excluded": bip_exc,
        "bipolar_axes_event_f1_n_axes": len(bip_inc),
        "pitch_roll_event_f1": pr_f1,
        "pitch_roll_event_f1_axes_included": pr_inc,
        "pitch_roll_event_f1_axes_excluded": pr_exc,
        "pitch_roll_event_f1_n_axes": len(pr_inc),
        "total_true_episodes": int(sum(per_axis[a]["n_true_episodes"] for a in TARGET_ORDER)),
        "total_pred_episodes": int(sum(per_axis[a]["n_pred_episodes"] for a in TARGET_ORDER)),
        "total_matched_episodes": int(sum(per_axis[a]["matched_episodes"] for a in TARGET_ORDER)),
        "total_missed_episodes": int(sum(per_axis[a]["missed_episodes"] for a in TARGET_ORDER)),
        "total_spurious_episodes": int(sum(per_axis[a]["spurious_episodes"] for a in TARGET_ORDER)),
    }

    return {
        "metrics_version": EVENT_METRICS_VERSION,
        "active_threshold": float(active_threshold),
        "tolerance_ms": float(tolerance_ms),
        "nominal_dt_ms": float(nominal_dt_ms),
        "matching_mode": "onset_tolerance",
        "matching_rule": (
            "Strict one-to-one intrasegment matching requiring |pred.start_ns - true.start_ns| <= tolerance_ms "
            "and identical direction (ranked by |onset_delay| then temporal IoU). "
            "Interval-overlap matching is reported separately in `interval_overlap_diagnostic`. "
            "Tolerance is evaluation-only and never shifts training targets."
        ),
        "per_axis": per_axis,
        "macro": macro,
    }


__all__ = [
    "CommandEpisode",
    "DEFAULT_EVENT_TOLERANCE_MS",
    "EVENT_METRICS_VERSION",
    "SENSITIVITY_TOLERANCES_MS",
    "SUPPORTED_MATCHING_MODES",
    "evaluate_temporal_events",
    "extract_axis_episodes",
    "match_episodes_one_to_one",
]
