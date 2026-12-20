"""Quantitative comparative dataset analysis (BC-01 V1 vs V2.1) and SVG visualizations (E05-I4.1).

Strictly operates on train splits (and read-only session metadata/quality_report inventory).
Never accesses `test` or `ood` splits for diagnostic or selection purposes.
Preserves exact existing metric definitions from `neuropilot.bc.evaluation.metrics`.
Never invents semantic maneuver labels (e.g. takeoff/landing) from throttle levels alone.
"""

from __future__ import annotations

from html import escape
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import pyarrow.parquet as pq

from neuropilot.bc.config import TARGET_ORDER, TARGET_RANGES
from neuropilot.bc.evaluation.metrics import ACTIVE_THRESHOLD, AXIS_CENTERS
from neuropilot.bc.sampling import select_segment_frame_indices

# Mutually exclusive partition of [0.0, 1.0] aligned with existing neutral [0.45, 0.55]
# and saturation [0.00, 0.05] / [0.95, 1.00] definitions. Zero boundary double-counting.
THROTTLE_BAND_SPECS: tuple[tuple[str, str], ...] = (
    ("0.00-0.05", "[0.00, 0.05]"),
    ("0.05-0.25", "(0.05, 0.25)"),
    ("0.25-0.45", "[0.25, 0.45)"),
    ("0.45-0.55", "[0.45, 0.55]"),
    ("0.55-0.75", "(0.55, 0.75)"),
    ("0.75-0.95", "[0.75, 0.95)"),
    ("0.95-1.00", "[0.95, 1.00]"),
)
THROTTLE_BAND_LABELS: tuple[str, ...] = tuple(k for k, _ in THROTTLE_BAND_SPECS)
AUTOCORR_LAGS: tuple[int, ...] = (1, 2, 3, 5, 10, 20)
CROSSCORR_LAGS: tuple[int, ...] = (-10, -5, -3, -2, -1, 0, 1, 2, 3, 5, 10)


def assign_throttle_band_indices(throttle: np.ndarray) -> np.ndarray:
    """Assign each throttle value in [0.0, 1.0] to exactly one mutually exclusive band index 0..6."""
    t = np.asarray(throttle, dtype=np.float64).reshape(-1)
    if t.size > 0 and (np.any(t < -1e-6) or np.any(t > 1.0 + 1e-6) or not np.isfinite(t).all()):
        raise ValueError("Throttle values must be finite and within [0.0, 1.0].")
    t_clamped = np.clip(t, 0.0, 1.0)
    idx = np.full(t_clamped.shape, -1, dtype=np.int32)
    idx[t_clamped <= 0.05] = 0
    idx[(t_clamped > 0.05) & (t_clamped < 0.25)] = 1
    idx[(t_clamped >= 0.25) & (t_clamped < 0.45)] = 2
    idx[(t_clamped >= 0.45) & (t_clamped <= 0.55)] = 3
    idx[(t_clamped > 0.55) & (t_clamped < 0.75)] = 4
    idx[(t_clamped >= 0.75) & (t_clamped < 0.95)] = 5
    idx[t_clamped >= 0.95] = 6
    if np.any(idx < 0):
        raise RuntimeError("Internal partition error: unassigned throttle value.")
    return idx


def _safe_float(v: float | None) -> float | None:
    if v is None or not np.isfinite(v):
        return None
    return float(v)


def _pearson(a: np.ndarray, b: np.ndarray) -> float | None:
    if a.size < 2 or b.size < 2:
        return None
    ac = a - np.mean(a)
    bc = b - np.mean(b)
    denom = float(np.sqrt(np.sum(ac * ac) * np.sum(bc * bc)))
    if denom < 1e-15:
        return None
    return _safe_float(float(np.clip(np.sum(ac * bc) / denom, -1.0, 1.0)))


def load_snapshot_split_records(snapshot_dir: Path, split: str) -> dict[str, Any]:
    """Load deterministic ordered rows of a split (only train or val permitted here)."""
    if split not in ("train", "val"):
        raise PermissionError(f"Dataset comparison analysis only permits 'train' or 'val', got {split!r}.")
    table = pq.read_table(Path(snapshot_dir) / "index.parquet")
    splits = table["split"].to_pylist()
    sids = table["session_id"].to_pylist()
    maps = table["map"].to_pylist()
    segs = table["segment_id"].to_pylist()
    caps = table["capture_ns"].to_pylist()
    thrs = table["throttle"].to_pylist()
    yaws = table["yaw"].to_pylist()
    pits = table["pitch"].to_pylist()
    rols = table["roll"].to_pylist()

    rows = []
    for i, sp in enumerate(splits):
        if sp != split:
            continue
        rows.append((
            str(sids[i]),
            int(segs[i]),
            int(caps[i]),
            str(maps[i]),
            float(thrs[i]),
            float(yaws[i]),
            float(pits[i]),
            float(rols[i]),
        ))
    rows.sort(key=lambda r: (r[0], r[1], r[2]))
    return {
        "session_id": [r[0] for r in rows],
        "segment_id": [r[1] for r in rows],
        "capture_ns": np.asarray([r[2] for r in rows], dtype=np.int64),
        "map": [r[3] for r in rows],
        "targets": np.asarray([[r[4], r[5], r[6], r[7]] for r in rows], dtype=np.float64),
    }


def _group_segments(session_ids: Sequence[str], segment_ids: Sequence[int], capture_ns: np.ndarray) -> list[np.ndarray]:
    grouped: dict[tuple[str, int], list[int]] = {}
    for i in range(len(session_ids)):
        grouped.setdefault((str(session_ids[i]), int(segment_ids[i])), []).append(i)
    segments: list[np.ndarray] = []
    for key in sorted(grouped.keys()):
        idxs = sorted(grouped[key], key=lambda idx: int(capture_ns[idx]))
        segments.append(np.asarray(idxs, dtype=np.int64))
    return segments


def _compute_intrasegment_autocorr(series: np.ndarray, segments: Sequence[np.ndarray], lags: Sequence[int]) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    for lag in lags:
        xs: list[np.ndarray] = []
        ys: list[np.ndarray] = []
        for seg_idx in segments:
            if seg_idx.size > lag:
                xs.append(series[seg_idx[:-lag]])
                ys.append(series[seg_idx[lag:]])
        if xs:
            out[str(lag)] = _pearson(np.concatenate(xs), np.concatenate(ys))
        else:
            out[str(lag)] = None
    return out


def _compute_intrasegment_crosscorr(
    x_series: np.ndarray,
    y_series: np.ndarray,
    segments: Sequence[np.ndarray],
    lags: Sequence[int],
) -> dict[str, float | None]:
    """Compute corr(x[t], y[t + lag]) intrasegment.

    Positive lag k > 0 correlates x[t] with future y[t + k] (y lags behind x by k steps).
    Negative lag k < 0 correlates x[t] with past y[t + k] (x lags behind y by |k| steps).
    """
    out: dict[str, float | None] = {}
    for lag in lags:
        xs: list[np.ndarray] = []
        ys: list[np.ndarray] = []
        for seg_idx in segments:
            n = seg_idx.size
            if lag == 0 and n >= 2:
                xs.append(x_series[seg_idx])
                ys.append(y_series[seg_idx])
            elif lag > 0 and n > lag:
                xs.append(x_series[seg_idx[:-lag]])
                ys.append(y_series[seg_idx[lag:]])
            elif lag < 0 and n > -lag:
                k = -lag
                xs.append(x_series[seg_idx[k:]])
                ys.append(y_series[seg_idx[:-k]])
        if xs:
            out[str(lag)] = _pearson(np.concatenate(xs), np.concatenate(ys))
        else:
            out[str(lag)] = None
    return out


def _compute_throttle_pulses(
    throttle: np.ndarray,
    capture_ns: np.ndarray,
    segments: Sequence[np.ndarray],
    total_duration_s: float,
    nominal_dt_s: float = 0.05,
) -> dict[str, Any]:
    """Measure contiguous intrasegment runs (pulses) of throttle regimes without semantic labels."""
    regimes = {
        "above_center_gt_0_55": lambda v: v > 0.55,
        "high_sat_ge_0_95": lambda v: v >= 0.95,
        "below_center_lt_0_45": lambda v: v < 0.45,
        "low_le_0_05": lambda v: v <= 0.05,
    }
    results: dict[str, Any] = {}
    dur_min = max(total_duration_s / 60.0, 1e-9)

    for name, pred in regimes.items():
        durations_s: list[float] = []
        sample_lengths: list[int] = []
        for seg_idx in segments:
            mask = pred(throttle[seg_idx])
            run_start: int | None = None
            for pos, flag in enumerate(mask.tolist()):
                if flag and run_start is None:
                    run_start = pos
                elif not flag and run_start is not None:
                    end_pos = pos - 1
                    n_pts = end_pos - run_start + 1
                    dt_s = (
                        float(capture_ns[seg_idx[end_pos]] - capture_ns[seg_idx[run_start]]) / 1e9
                        + nominal_dt_s
                    )
                    durations_s.append(dt_s)
                    sample_lengths.append(n_pts)
                    run_start = None
            if run_start is not None:
                end_pos = len(mask) - 1
                n_pts = end_pos - run_start + 1
                dt_s = (
                    float(capture_ns[seg_idx[end_pos]] - capture_ns[seg_idx[run_start]]) / 1e9
                    + nominal_dt_s
                )
                durations_s.append(dt_s)
                sample_lengths.append(n_pts)

        if durations_s:
            d_arr = np.asarray(durations_s, dtype=np.float64)
            results[name] = {
                "pulse_count": int(d_arr.size),
                "pulses_per_min": round(float(d_arr.size / dur_min), 3),
                "mean_duration_s": round(float(np.mean(d_arr)), 3),
                "median_duration_s": round(float(np.median(d_arr)), 3),
                "p95_duration_s": round(float(np.percentile(d_arr, 95)), 3),
                "max_duration_s": round(float(np.max(d_arr)), 3),
                "total_samples_in_pulses": int(sum(sample_lengths)),
            }
        else:
            results[name] = {
                "pulse_count": 0,
                "pulses_per_min": 0.0,
                "mean_duration_s": None,
                "median_duration_s": None,
                "p95_duration_s": None,
                "max_duration_s": None,
                "total_samples_in_pulses": 0,
            }
    return results


def analyze_command_population(
    targets: np.ndarray,
    session_ids: Sequence[str],
    segment_ids: Sequence[int],
    capture_ns: np.ndarray,
    *,
    nominal_dt_s: float = 0.05,
) -> dict[str, Any]:
    """Compute full statistical, temporal, transition, pulse, and joint distribution summary."""
    yt = np.asarray(targets, dtype=np.float64)
    n = int(yt.shape[0])
    segments = _group_segments(session_ids, segment_ids, capture_ns)

    effective_duration_s = 0.0
    for seg_idx in segments:
        if seg_idx.size >= 2:
            effective_duration_s += float(capture_ns[seg_idx[-1]] - capture_ns[seg_idx[0]]) / 1e9 + nominal_dt_s
        elif seg_idx.size == 1:
            effective_duration_s += nominal_dt_s

    per_axis: dict[str, Any] = {}
    for col_idx, axis in enumerate(TARGET_ORDER):
        vals = yt[:, col_idx]
        lo, hi = TARGET_RANGES[axis]
        center = AXIS_CENTERS[axis]
        pcts = np.percentile(vals, [1, 5, 25, 50, 75, 95, 99]) if n else [None] * 7
        hist_counts, hist_edges = np.histogram(vals, bins=10, range=(lo, hi))

        neutral_mask = np.abs(vals - center) <= ACTIVE_THRESHOLD
        active_mask = ~neutral_mask
        if axis == "throttle":
            extreme_mask = (vals <= 0.10) | (vals >= 0.90)
            sat_low_mask = vals <= 0.05
            sat_high_mask = vals >= 0.95
            exact_lim_mask = (vals <= 1e-6) | (vals >= 1.0 - 1e-6)
        else:
            extreme_mask = np.abs(vals) >= 0.80
            sat_low_mask = vals <= -0.95
            sat_high_mask = vals >= 0.95
            exact_lim_mask = np.abs(vals) >= (1.0 - 1e-6)

        # First differences strictly intrasegment
        diffs: list[np.ndarray] = []
        for seg_idx in segments:
            if seg_idx.size >= 2:
                diffs.append(np.abs(np.diff(vals[seg_idx])))
        if diffs:
            abs_d = np.concatenate(diffs)
            first_diff = {
                "n_transitions": int(abs_d.size),
                "mean_abs_diff": _safe_float(float(np.mean(abs_d))),
                "median_abs_diff": _safe_float(float(np.median(abs_d))),
                "p95_abs_diff": _safe_float(float(np.percentile(abs_d, 95))),
                "max_abs_diff": _safe_float(float(np.max(abs_d))),
                "zero_diff_pct": round(float(np.mean(abs_d <= 1e-7) * 100.0), 3),
            }
        else:
            first_diff = {
                "n_transitions": 0,
                "mean_abs_diff": None,
                "median_abs_diff": None,
                "p95_abs_diff": None,
                "max_abs_diff": None,
                "zero_diff_pct": None,
            }

        per_axis[axis] = {
            "n_samples": n,
            "mean": _safe_float(float(np.mean(vals))) if n else None,
            "median": _safe_float(float(np.median(vals))) if n else None,
            "std": _safe_float(float(np.std(vals))) if n else None,
            "min": _safe_float(float(np.min(vals))) if n else None,
            "max": _safe_float(float(np.max(vals))) if n else None,
            "percentiles": {
                k: _safe_float(float(v)) if v is not None else None
                for k, v in zip(("p01", "p05", "p25", "p50", "p75", "p95", "p99"), pcts)
            },
            "neutral_pct": round(float(np.mean(neutral_mask) * 100.0), 3) if n else None,
            "active_pct": round(float(np.mean(active_mask) * 100.0), 3) if n else None,
            "active_pos_pct": round(float(np.mean((vals - center) > ACTIVE_THRESHOLD) * 100.0), 3) if n else None,
            "active_neg_pct": round(float(np.mean((vals - center) < -ACTIVE_THRESHOLD) * 100.0), 3) if n else None,
            "extreme_pct": round(float(np.mean(extreme_mask) * 100.0), 3) if n else None,
            "saturation_low_pct": round(float(np.mean(sat_low_mask) * 100.0), 3) if n else None,
            "saturation_high_pct": round(float(np.mean(sat_high_mask) * 100.0), 3) if n else None,
            "saturation_total_pct": round(float(np.mean(sat_low_mask | sat_high_mask) * 100.0), 3) if n else None,
            "exact_limit_pct": round(float(np.mean(exact_lim_mask) * 100.0), 3) if n else None,
            "histogram_10_bins": {
                "edges": [round(float(e), 3) for e in hist_edges.tolist()],
                "counts": [int(c) for c in hist_counts.tolist()],
                "pcts": [round(float(c / max(n, 1) * 100.0), 3) for c in hist_counts.tolist()],
            },
            "first_diff": first_diff,
            "autocorrelation": _compute_intrasegment_autocorr(vals, segments, AUTOCORR_LAGS),
        }

    # Mutually exclusive throttle bands + 7x7 transition matrix
    band_idx = assign_throttle_band_indices(yt[:, 0])
    band_counts = [int(np.sum(band_idx == k)) for k in range(len(THROTTLE_BAND_SPECS))]
    assert sum(band_counts) == n, "Throttle bands must partition all samples without double counting."
    throttle_bands = {
        label: {
            "interval": interval,
            "count": band_counts[k],
            "pct": round(float(band_counts[k] / max(n, 1) * 100.0), 3),
        }
        for k, (label, interval) in enumerate(THROTTLE_BAND_SPECS)
    }

    trans_mat = np.zeros((7, 7), dtype=np.int64)
    for seg_idx in segments:
        if seg_idx.size >= 2:
            b_prev = band_idx[seg_idx[:-1]]
            b_curr = band_idx[seg_idx[1:]]
            for a, b in zip(b_prev.tolist(), b_curr.tolist()):
                trans_mat[a, b] += 1
    total_band_trans = int(trans_mat.sum())
    off_diag = total_band_trans - int(np.trace(trans_mat))
    upward = int(np.triu(trans_mat, k=1).sum())
    downward = int(np.tril(trans_mat, k=-1).sum())
    large_jumps = int(sum(trans_mat[i, j] for i in range(7) for j in range(7) if abs(i - j) >= 2))

    # Joint distribution of the 4 axes
    yaw_act = np.abs(yt[:, 1]) > ACTIVE_THRESHOLD
    pit_act = np.abs(yt[:, 2]) > ACTIVE_THRESHOLD
    rol_act = np.abs(yt[:, 3]) > ACTIVE_THRESHOLD
    n_bip_act = yaw_act.astype(int) + pit_act.astype(int) + rol_act.astype(int)
    bipolar_active_count_pct = {
        str(k): round(float(np.mean(n_bip_act == k) * 100.0), 3) if n else 0.0
        for k in range(4)
    }
    bipolar_combos: dict[str, int] = {}
    joint_combos: dict[str, int] = {}
    t_coarse = np.where(yt[:, 0] <= 0.05, "thr<=0.05",
               np.where(yt[:, 0] < 0.45, "thr(0.05,0.45)",
               np.where(yt[:, 0] <= 0.55, "thr[0.45,0.55]",
               np.where(yt[:, 0] < 0.95, "thr(0.55,0.95)", "thr>=0.95"))))
    for i in range(n):
        active_names = [ax for ax, flag in (("yaw", yaw_act[i]), ("pitch", pit_act[i]), ("roll", rol_act[i])) if flag]
        b_label = "+".join(active_names) if active_names else "neutral_bipolars"
        bipolar_combos[b_label] = bipolar_combos.get(b_label, 0) + 1
        j_label = f"{t_coarse[i]} | {b_label}"
        joint_combos[j_label] = joint_combos.get(j_label, 0) + 1

    joint_sorted = sorted(
        (
            {"combo": k, "count": v, "pct": round(float(v / max(n, 1) * 100.0), 3)}
            for k, v in joint_combos.items()
        ),
        key=lambda x: -x["count"],
    )

    # 4x4 correlation matrix + throttle-pitch cross-correlation across lags
    corr_matrix: dict[str, dict[str, float | None]] = {}
    for i, a1 in enumerate(TARGET_ORDER):
        corr_matrix[a1] = {}
        for j, a2 in enumerate(TARGET_ORDER):
            corr_matrix[a1][a2] = _pearson(yt[:, i], yt[:, j])

    thr_pit_crosscorr = _compute_intrasegment_crosscorr(yt[:, 0], yt[:, 2], segments, CROSSCORR_LAGS)
    yaw_rol_crosscorr = _compute_intrasegment_crosscorr(yt[:, 1], yt[:, 3], segments, CROSSCORR_LAGS)

    pulses = _compute_throttle_pulses(yt[:, 0], capture_ns, segments, effective_duration_s, nominal_dt_s)

    return {
        "n_samples": n,
        "n_segments": len(segments),
        "effective_duration_s": round(effective_duration_s, 3),
        "per_axis": per_axis,
        "throttle_bands": throttle_bands,
        "throttle_band_transitions": {
            "band_labels": list(THROTTLE_BAND_LABELS),
            "matrix_counts": trans_mat.tolist(),
            "total_transitions": total_band_trans,
            "band_change_count": off_diag,
            "band_change_pct": round(float(off_diag / max(total_band_trans, 1) * 100.0), 3),
            "upward_band_transitions": upward,
            "downward_band_transitions": downward,
            "large_jump_ge2_bands_count": large_jumps,
        },
        "throttle_pulses": pulses,
        "joint_distribution": {
            "active_bipolar_count_pct": bipolar_active_count_pct,
            "bipolar_combos_pct": {
                k: round(float(v / max(n, 1) * 100.0), 3)
                for k, v in sorted(bipolar_combos.items(), key=lambda kv: -kv[1])
            },
            "top_joint_combos": joint_sorted[:15],
            "low_coverage_joint_combos_lt_1pct": [c for c in joint_sorted if c["pct"] < 1.0],
        },
        "correlation_matrix": corr_matrix,
        "throttle_pitch_pearson_r": corr_matrix["throttle"]["pitch"],
        "cross_correlation": {
            "throttle_vs_pitch_lag_y": thr_pit_crosscorr,
            "yaw_vs_roll_lag_y": yaw_rol_crosscorr,
        },
    }


def build_sessions_inventory(
    sessions_root: Path,
    *,
    v1_manifest: Mapping[str, Any],
    v2_1_config: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """Build complete official inventory of all sessions in `data/sessions/`."""
    sroot = Path(sessions_root).resolve()
    v1_split_by_sid = {s["session_id"]: s["split"] for s in v1_manifest.get("sessions", [])}
    v2_splits = v2_1_config.get("splits", {})
    v2_split_by_sid: dict[str, str] = {}
    for sp, sids in v2_splits.items():
        for sid in sids:
            v2_split_by_sid[str(sid)] = sp
    map_lookup = dict(v2_1_config.get("session_maps", {}))

    inventory: list[dict[str, Any]] = []
    for d in sorted(sroot.iterdir()):
        if not d.is_dir() or not (d / "metadata.json").is_file():
            continue
        sid = d.name
        meta = json.loads((d / "metadata.json").read_text(encoding="utf-8"))
        qr = json.loads((d / "quality_report.json").read_text(encoding="utf-8")) if (d / "quality_report.json").is_file() else {}
        ft = pq.read_table(d / "frames.parquet", columns=["capture_ns", "valid"])
        caps = [int(c) for c, v in zip(ft["capture_ns"].to_pylist(), ft["valid"].to_pylist()) if v]
        est_20hz = len(select_segment_frame_indices(caps, 20)) if caps else 0

        is_new_since_v1 = sid not in v1_split_by_sid
        v2_role = v2_split_by_sid.get(sid, "unassigned")
        reasons = list(qr.get("rejection_reasons") or meta.get("rejection_reasons") or [])
        exclusion_reason: str | None = None
        if v2_role == "excluded":
            if sid in ("i5_a_idle_r2", "i5_b_axes", "i5_b_axes_r2", "i5_b_roll"):
                exclusion_reason = "Teste diagnóstico de hardware/eixos da Etapa E03 (não-voo)."
            elif sid == "v2_takeoff_landing_02":
                exclusion_reason = (
                    "Revisão semântica pendente (eligible_for_training=false: semantic_review_pending) "
                    "e mapa visual Forest/Nature distinto do domínio Freestyle-first."
                )
            elif sid == "v2_takeoff_landing_03_warehouse":
                vid = qr.get("video") or {}
                min_fps = vid.get("min_local_fps") if vid.get("min_local_fps") is not None else vid.get("window_fps_min")
                min_fps_str = f"{float(min_fps):.1f}" if min_fps is not None else "N/A"
                exclusion_reason = (
                    f"Reprovada tecnicamente (local_fps_below_minimum: janela mínima {min_fps_str} FPS < 54 FPS), "
                    "revisão semântica pendente e mapa Warehouse fora do treino Freestyle-first."
                )
            else:
                exclusion_reason = ", ".join(reasons) or "Excluída no manifesto experimental."

        inventory.append({
            "session_id": sid,
            "is_new_since_v1": is_new_since_v1,
            "map_metadata": meta.get("map"),
            "map_visual": map_lookup.get(sid, "unknown"),
            "schema_version": meta.get("schema_version"),
            "started_at": meta.get("started_at"),
            "duration_s": round(float(qr.get("duration_s") or 0.0), 2),
            "frames_total": int((qr.get("frames") or {}).get("total") or 0),
            "effective_fps": (qr.get("video") or {}).get("effective_fps"),
            "min_window_fps": (
                (qr.get("video") or {}).get("min_local_fps")
                if (qr.get("video") or {}).get("min_local_fps") is not None
                else (qr.get("video") or {}).get("window_fps_min")
            ),
            "session_status": meta.get("session_status"),
            "technical_status": qr.get("technical_status"),
            "semantic_review": qr.get("semantic_review"),
            "eligible_for_training": bool(meta.get("eligible_for_training") and qr.get("eligible_for_training")),
            "rejection_reasons": reasons,
            "estimated_samples_20hz": est_20hz,
            "v1_role": v1_split_by_sid.get(sid, "not_present"),
            "v2_1_role": v2_role,
            "exclusion_reason": exclusion_reason,
        })
    return inventory


# ---------------------------------------------------------------------------
# Individual zero-dependency SVG charts for V1 vs V2.1 dataset comparison
# ---------------------------------------------------------------------------

def _svg_open(w: int, h: int, title: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" style="background:#ffffff;font-family:sans-serif;">',
        f'<text x="{w / 2:.1f}" y="28" text-anchor="middle" font-size="16" '
        f'font-weight="bold" fill="#111827">{escape(title)}</text>',
    ]


def plot_v1_vs_v2_1_throttle_bands(v1_stats: Mapping[str, Any], v2_stats: Mapping[str, Any], out_path: Path) -> Path:
    w, h = 920, 440
    lines = _svg_open(w, h, "Cobertura de Throttle em Faixas Mutuamente Exclusivas — Treino V1 vs V2.1 (%)")
    x0, y0, pw, ph = 75, 65, 805, 285
    lines.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>')

    v1_pcts = [float(v1_stats["throttle_bands"][k]["pct"]) for k in THROTTLE_BAND_LABELS]
    v2_pcts = [float(v2_stats["throttle_bands"][k]["pct"]) for k in THROTTLE_BAND_LABELS]
    y_max = max(max(v1_pcts + v2_pcts) * 1.18, 10.0)

    for k in range(5):
        frac = k / 4.0
        gy = y0 + ph - frac * ph
        lines.append(f'<line x1="{x0}" y1="{gy:.1f}" x2="{x0 + pw}" y2="{gy:.1f}" stroke="#e2e8f0"/>')
        lines.append(f'<text x="{x0 - 8}" y="{gy + 4:.1f}" text-anchor="end" font-size="11" fill="#475569">{frac * y_max:.1f}%</text>')

    group_w = pw / len(THROTTLE_BAND_LABELS)
    bar_w = group_w * 0.34
    for i, (label, interval) in enumerate(THROTTLE_BAND_SPECS):
        gx = x0 + i * group_w + group_w * 0.16
        for b_idx, (val, col) in enumerate(((v1_pcts[i], "#2563eb"), (v2_pcts[i], "#059669"))):
            bh = (val / y_max) * ph
            bx = gx + b_idx * (bar_w + 3)
            by = y0 + ph - bh
            lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" fill="{col}" opacity="0.9"/>')
            lines.append(f'<text x="{bx + bar_w / 2:.1f}" y="{by - 4:.1f}" text-anchor="middle" font-size="9" fill="#1e293b">{val:.1f}%</text>')
        lines.append(f'<text x="{x0 + (i + 0.5) * group_w:.1f}" y="{y0 + ph + 18}" text-anchor="middle" font-size="11" font-weight="bold" fill="#1e293b">{escape(interval)}</text>')

    # Legend
    lx, ly = x0, y0 + ph + 50
    for lbl, col in (("V1 Train (N=7.207)", "#2563eb"), ("V2.1 Train (N=13.209)", "#059669")):
        lines.append(f'<rect x="{lx}" y="{ly - 10}" width="14" height="12" fill="{col}"/>')
        lines.append(f'<text x="{lx + 20}" y="{ly}" font-size="12" fill="#1e293b">{lbl}</text>')
        lx += 200

    lines.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def plot_v1_vs_v2_1_axis_distributions(v1_stats: Mapping[str, Any], v2_stats: Mapping[str, Any], out_path: Path) -> Path:
    w, h = 920, 580
    lines = _svg_open(w, h, "Distribuicao dos Comandos (10 Faixas, %) — Treino V1 vs V2.1")
    panels = [(0, 65, 58), (1, 495, 58), (2, 65, 315), (3, 495, 315)]
    pw, ph = 385, 195

    for col_idx, x0, y0 in panels:
        axis = TARGET_ORDER[col_idx]
        lo, hi = TARGET_RANGES[axis]
        h1 = v1_stats["per_axis"][axis]["histogram_10_bins"]["pcts"]
        h2 = v2_stats["per_axis"][axis]["histogram_10_bins"]["pcts"]
        y_max = max(max(h1 + h2) * 1.15, 5.0)

        lines.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>')
        lines.append(
            f'<text x="{x0 + pw / 2:.1f}" y="{y0 - 8}" text-anchor="middle" '
            f'font-size="13" font-weight="bold" fill="#1e293b">{axis} [{lo:.0f}, {hi:.0f}]</text>'
        )
        bin_w = pw / 10.0
        for b in range(10):
            for s_idx, (val, col) in enumerate(((h1[b], "#2563eb"), (h2[b], "#059669"))):
                bh = (val / y_max) * (ph - 12)
                bx = x0 + b * bin_w + 2 + s_idx * (bin_w * 0.44)
                by = y0 + ph - bh
                lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{max(2.0, bin_w * 0.42):.1f}" height="{bh:.1f}" fill="{col}" opacity="0.85"/>')
        for lbl, frac in ((f"{lo:.1f}", 0.0), (f"{(lo + hi) / 2:.1f}", 0.5), (f"{hi:.1f}", 1.0)):
            lines.append(f'<text x="{x0 + frac * pw:.1f}" y="{y0 + ph + 15}" text-anchor="middle" font-size="10" fill="#475569">{lbl}</text>')
        lines.append(f'<text x="{x0 - 6}" y="{y0 + 14}" text-anchor="end" font-size="10" fill="#475569">{y_max:.0f}%</text>')

    lx, ly = 65, 560
    for lbl, col in (("V1 Train", "#2563eb"), ("V2.1 Train", "#059669")):
        lines.append(f'<rect x="{lx}" y="{ly - 10}" width="14" height="12" fill="{col}"/>')
        lines.append(f'<text x="{lx + 20}" y="{ly}" font-size="12" fill="#1e293b">{lbl}</text>')
        lx += 140

    lines.append("</svg>")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def plot_v1_vs_v2_1_activity_rates(v1_stats: Mapping[str, Any], v2_stats: Mapping[str, Any], out_path: Path) -> Path:
    w, h = 900, 440
    lines = _svg_open(w, h, "Percentual de Comandos Ativos e Saturacao por Eixo — Treino V1 vs V2.1")
    x0, y0, pw, ph = 75, 65, 785, 285
    lines.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>')
    y_max = 100.0
    for k in range(5):
        frac = k / 4.0
        gy = y0 + ph - frac * ph
        lines.append(f'<line x1="{x0}" y1="{gy:.1f}" x2="{x0 + pw}" y2="{gy:.1f}" stroke="#e2e8f0"/>')
        lines.append(f'<text x="{x0 - 8}" y="{gy + 4:.1f}" text-anchor="end" font-size="11" fill="#475569">{frac * y_max:.0f}%</text>')

    group_w = pw / 4.0
    bar_w = (group_w * 0.72) / 4.0
    series = [
        ("V1 Ativo%", lambda s, a: s["per_axis"][a]["active_pct"], "#2563eb"),
        ("V2.1 Ativo%", lambda s, a: s["per_axis"][a]["active_pct"], "#059669"),
        ("V1 Sat%", lambda s, a: s["per_axis"][a]["saturation_total_pct"], "#93c5fd"),
        ("V2.1 Sat%", lambda s, a: s["per_axis"][a]["saturation_total_pct"], "#6ee7b7"),
    ]
    for g_idx, ax in enumerate(TARGET_ORDER):
        gx = x0 + g_idx * group_w + group_w * 0.14
        for b_idx, (lbl, fn, col) in enumerate(series):
            src = v1_stats if "V1 " in lbl else v2_stats
            val = float(fn(src, ax))
            bh = (val / y_max) * ph
            bx = gx + b_idx * bar_w
            by = y0 + ph - bh
            lines.append(f'<rect x="{bx + 1:.1f}" y="{by:.1f}" width="{max(2.0, bar_w - 2):.1f}" height="{bh:.1f}" fill="{col}"/>')
            lines.append(f'<text x="{bx + bar_w / 2:.1f}" y="{by - 4:.1f}" text-anchor="middle" font-size="9" fill="#1e293b">{val:.1f}</text>')
        lines.append(f'<text x="{x0 + (g_idx + 0.5) * group_w:.1f}" y="{y0 + ph + 20}" text-anchor="middle" font-size="13" font-weight="bold" fill="#1e293b">{ax}</text>')

    lx, ly = x0, y0 + ph + 50
    for lbl, _, col in series:
        lines.append(f'<rect x="{lx}" y="{ly - 10}" width="14" height="12" fill="{col}"/>')
        lines.append(f'<text x="{lx + 20}" y="{ly}" font-size="12" fill="#1e293b">{lbl}</text>')
        lx += 160

    lines.append("</svg>")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def plot_v1_vs_v2_1_autocorrelation(v1_stats: Mapping[str, Any], v2_stats: Mapping[str, Any], out_path: Path) -> Path:
    w, h = 920, 580
    lines = _svg_open(w, h, "Autocorrelacao Intrassegmento por Defasagem (20 Hz) — Treino V1 vs V2.1")
    panels = [(0, 65, 58), (1, 495, 58), (2, 65, 315), (3, 495, 315)]
    pw, ph = 385, 195
    lag_vals = list(AUTOCORR_LAGS)
    max_lag = max(lag_vals)

    for col_idx, x0, y0 in panels:
        axis = TARGET_ORDER[col_idx]
        lines.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>')
        lines.append(f'<text x="{x0 + pw / 2:.1f}" y="{y0 - 8}" text-anchor="middle" font-size="13" font-weight="bold" fill="#1e293b">{axis}</text>')
        for v in (1.0, 0.5, 0.0, -0.2):
            gy = y0 + ph - ((v - (-0.2)) / 1.2) * ph
            lines.append(f'<line x1="{x0}" y1="{gy:.1f}" x2="{x0 + pw}" y2="{gy:.1f}" stroke="#e2e8f0"/>')
            lines.append(f'<text x="{x0 - 6}" y="{gy + 4:.1f}" text-anchor="end" font-size="10" fill="#475569">{v:.1f}</text>')

        for stats, col in ((v1_stats, "#2563eb"), (v2_stats, "#059669")):
            pts = []
            for lag in lag_vals:
                r = stats["per_axis"][axis]["autocorrelation"].get(str(lag))
                if r is None:
                    continue
                px = x0 + ((lag - 1) / max(max_lag - 1, 1)) * pw
                py = y0 + ph - ((float(r) - (-0.2)) / 1.2) * ph
                pts.append(f"{px:.1f},{py:.1f}")
                lines.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3" fill="{col}"/>')
            if len(pts) >= 2:
                lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="2" points="{" ".join(pts)}"/>')

        for lag in (1, 5, 10, 20):
            px = x0 + ((lag - 1) / max(max_lag - 1, 1)) * pw
            lines.append(f'<text x="{px:.1f}" y="{y0 + ph + 15}" text-anchor="middle" font-size="10" fill="#475569">{lag * 50}ms</text>')

    lx, ly = 65, 560
    for lbl, col in (("V1 Train", "#2563eb"), ("V2.1 Train", "#059669")):
        lines.append(f'<line x1="{lx}" y1="{ly - 4}" x2="{lx + 20}" y2="{ly - 4}" stroke="{col}" stroke-width="2.5"/>')
        lines.append(f'<text x="{lx + 26}" y="{ly}" font-size="12" fill="#1e293b">{lbl}</text>')
        lx += 140

    lines.append("</svg>")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def plot_v1_vs_v2_1_crosscorr(v1_stats: Mapping[str, Any], v2_stats: Mapping[str, Any], out_path: Path) -> Path:
    w, h = 880, 420
    lines = _svg_open(w, h, "Correlacao Cruzada Throttle(t) vs Pitch(t + lag) (20 Hz) — V1 vs V2.1")
    x0, y0, pw, ph = 75, 65, 765, 265
    lines.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>')
    y_lo, y_hi = -0.6, 0.6
    for v in (-0.6, -0.3, 0.0, 0.3, 0.6):
        gy = y0 + ph - ((v - y_lo) / (y_hi - y_lo)) * ph
        dash = ' stroke-dasharray="4,3"' if abs(v) < 1e-9 else ""
        lines.append(f'<line x1="{x0}" y1="{gy:.1f}" x2="{x0 + pw}" y2="{gy:.1f}" stroke="#cbd5e1"{dash}/>')
        lines.append(f'<text x="{x0 - 8}" y="{gy + 4:.1f}" text-anchor="end" font-size="11" fill="#475569">{v:+.1f}</text>')

    zx = x0 + 0.5 * pw
    lines.append(f'<line x1="{zx:.1f}" y1="{y0}" x2="{zx:.1f}" y2="{y0 + ph}" stroke="#94a3b8" stroke-dasharray="4,3"/>')

    lags = list(CROSSCORR_LAGS)
    l_min, l_max = min(lags), max(lags)
    for stats, col in ((v1_stats, "#2563eb"), (v2_stats, "#059669")):
        pts = []
        cc = stats["cross_correlation"]["throttle_vs_pitch_lag_y"]
        for lag in lags:
            r = cc.get(str(lag))
            if r is None:
                continue
            px = x0 + ((lag - l_min) / (l_max - l_min)) * pw
            py = y0 + ph - ((float(np.clip(r, y_lo, y_hi)) - y_lo) / (y_hi - y_lo)) * ph
            pts.append(f"{px:.1f},{py:.1f}")
            lines.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="3.5" fill="{col}"/>')
        if len(pts) >= 2:
            lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.2" points="{" ".join(pts)}"/>')

    for lag in (-10, -5, 0, 5, 10):
        px = x0 + ((lag - l_min) / (l_max - l_min)) * pw
        lines.append(f'<text x="{px:.1f}" y="{y0 + ph + 18}" text-anchor="middle" font-size="11" fill="#475569">{lag * 50:+d}ms</text>')
    lines.append(f'<text x="{x0 + pw / 2:.1f}" y="{y0 + ph + 36}" text-anchor="middle" font-size="11" fill="#334155">Defasagem em Pitch (lag positivo = pitch apos throttle)</text>')

    lx, ly = x0, y0 + ph + 62
    for lbl, col in (("V1 Train", "#2563eb"), ("V2.1 Train", "#059669")):
        lines.append(f'<line x1="{lx}" y1="{ly - 4}" x2="{lx + 20}" y2="{ly - 4}" stroke="{col}" stroke-width="2.5"/>')
        lines.append(f'<text x="{lx + 26}" y="{ly}" font-size="12" fill="#1e293b">{lbl}</text>')
        lx += 150

    lines.append("</svg>")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def run_v1_vs_v2_1_dataset_comparison(
    *,
    v1_snapshot_dir: Path,
    v2_1_snapshot_dir: Path,
    v2_1_config_path: Path,
    sessions_root: Path,
    output_dir: Path,
    doc_md_path: Path | None = None,
) -> dict[str, Any]:
    """Run complete comparative dataset analysis V1 vs V2.1 (train splits + session inventory)."""
    v1_manifest = json.loads((Path(v1_snapshot_dir) / "snapshot_manifest.json").read_text(encoding="utf-8"))
    v2_manifest = json.loads((Path(v2_1_snapshot_dir) / "snapshot_manifest.json").read_text(encoding="utf-8"))
    v2_cfg = json.loads(Path(v2_1_config_path).read_text(encoding="utf-8"))

    inventory = build_sessions_inventory(sessions_root, v1_manifest=v1_manifest, v2_1_config=v2_cfg)

    v1_tr = load_snapshot_split_records(v1_snapshot_dir, "train")
    v2_tr = load_snapshot_split_records(v2_1_snapshot_dir, "train")
    val_rec = load_snapshot_split_records(v2_1_snapshot_dir, "val")

    v1_stats = analyze_command_population(
        v1_tr["targets"], v1_tr["session_id"], v1_tr["segment_id"], v1_tr["capture_ns"]
    )
    v2_stats = analyze_command_population(
        v2_tr["targets"], v2_tr["session_id"], v2_tr["segment_id"], v2_tr["capture_ns"]
    )
    val_stats = analyze_command_population(
        val_rec["targets"], val_rec["session_id"], val_rec["segment_id"], val_rec["capture_ns"]
    )

    # Per-session breakdown for all train sessions in V2.1 (includes V1 sessions + new session)
    per_session: dict[str, Any] = {}
    s_arr = np.asarray(v2_tr["session_id"], dtype=object)
    for sid in sorted(set(v2_tr["session_id"])):
        mask = s_arr == sid
        idxs = np.where(mask)[0]
        per_session[sid] = analyze_command_population(
            v2_tr["targets"][idxs],
            [v2_tr["session_id"][i] for i in idxs],
            [v2_tr["segment_id"][i] for i in idxs],
            v2_tr["capture_ns"][idxs],
        )

    out_dir = Path(output_dir).resolve()
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    plot_paths = [
        plot_v1_vs_v2_1_throttle_bands(v1_stats, v2_stats, plots_dir / "v1_vs_v2_1_throttle_bands.svg"),
        plot_v1_vs_v2_1_axis_distributions(v1_stats, v2_stats, plots_dir / "v1_vs_v2_1_axis_distributions.svg"),
        plot_v1_vs_v2_1_activity_rates(v1_stats, v2_stats, plots_dir / "v1_vs_v2_1_activity_rates.svg"),
        plot_v1_vs_v2_1_autocorrelation(v1_stats, v2_stats, plots_dir / "v1_vs_v2_1_autocorrelation.svg"),
        plot_v1_vs_v2_1_crosscorr(v1_stats, v2_stats, plots_dir / "v1_vs_v2_1_throttle_pitch_crosscorr.svg"),
    ]

    payload = {
        "v1_snapshot_id": v1_manifest["snapshot_id"],
        "v1_manifest_digest": v1_manifest["manifest_digest"],
        "v1_normalization": v1_manifest["normalization"],
        "v2_1_snapshot_id": v2_manifest["snapshot_id"],
        "v2_1_manifest_digest": v2_manifest["manifest_digest"],
        "v2_1_normalization": v2_manifest["normalization"],
        "sessions_inventory": inventory,
        "train_v1": v1_stats,
        "train_v2_1": v2_stats,
        "val_historical": val_stats,
        "per_train_session": per_session,
        "plots": [p.name for p in plot_paths],
    }

    (out_dir / "dataset_comparison_v1_vs_v2_1.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    md = render_dataset_comparison_md(payload)
    (out_dir / "dataset_comparison_v1_vs_v2_1.md").write_text(md, encoding="utf-8")
    if doc_md_path is not None:
        p = Path(doc_md_path).resolve()
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(md, encoding="utf-8")
    return payload


def _f(v: float | None, d: int = 4) -> str:
    return "N/A" if v is None else f"{v:.{d}f}"


def render_dataset_comparison_md(payload: Mapping[str, Any]) -> str:
    v1 = payload["train_v1"]
    v2 = payload["train_v2_1"]
    inv = payload["sessions_inventory"]
    per_s = payload["per_train_session"]

    lines = [
        "# NeuroPilot — E05-I4.1: Inventário de Sessões e Comparação Quantitativa de Datasets (`V1` vs `V2.1`)",
        "",
        f"- **Snapshot V1 (preservado integralmente):** `{payload['v1_snapshot_id']}` (`manifest_digest = {payload['v1_manifest_digest'][:16]}…`)",
        f"- **Snapshot V2.1 (novo, versionado):** `{payload['v2_1_snapshot_id']}` (`manifest_digest = {payload['v2_1_manifest_digest'][:16]}…`)",
        f"- **Normalização RGB V1 (train-only):** `mean = {payload['v1_normalization']['mean']}`, `std = {payload['v1_normalization']['std']}`",
        f"- **Normalização RGB V2.1 (train-only):** `mean = {payload['v2_1_normalization']['mean']}`, `std = {payload['v2_1_normalization']['std']}`",
        "- **Holdouts (`test` e `ood`):** estritamente bloqueados e **não** acessados nesta análise.",
        "- **Ressalva semântica obrigatória:** faixas de `throttle` baixo ou alto refletem apenas distribuição do sinal de comando. Sem telemetria de altitude, velocidade ou contato com o solo, nenhum trecho é classificado automaticamente como decolagem ou pouso.",
        "",
        "---",
        "",
        "## 1. Inventário Completo das Sessões em `data/sessions/`",
        "",
        "| Sessão | Nova pós-V1? | Mapa (meta / visual) | Duração (s) | Frames (60 Hz) | Est. 20 Hz | Técnico | Semântico | Elegível | Papel V2.1 | Motivo de Exclusão |",
        "|---|---|---|---:|---:|---:|---|---|---|---|---|",
    ]
    for row in inv:
        new_flag = "**Sim**" if row["is_new_since_v1"] else "Não"
        map_str = f"{row['map_metadata'] or 'null'} / **{row['map_visual']}**"
        excl = row["exclusion_reason"] or "—"
        lines.append(
            f"| `{row['session_id']}` | {new_flag} | {map_str} | {row['duration_s']:.2f} | "
            f"{row['frames_total']:,} | {row['estimated_samples_20hz']:,} | `{row['technical_status']}` | "
            f"`{row['semantic_review']}` | `{'Sim' if row['eligible_for_training'] else 'Não'}` | "
            f"`{row['v2_1_role']}` | {excl} |"
        )

    n1, n2 = v1["n_samples"], v2["n_samples"]
    d1, d2 = v1["effective_duration_s"], v2["effective_duration_s"]
    lines.extend([
        "",
        "### Decisão sobre Validação Complementar",
        "",
        "- Entre as 3 novas sessões gravadas após a V1, **apenas `v2_takeoff_landing_01`** está oficialmente elegível e pertence ao mapa Freestyle (`v2_takeoff_landing_02` está com `semantic_review_pending` e foi gravada no mapa visual `Forest`; `v2_takeoff_landing_03_warehouse` foi reprovada por `local_fps_below_minimum = 33,0 FPS < 54 FPS`, além de estar pendente e no mapa `Warehouse`).",
        "- Portanto, **não há sessões Freestyle elegíveis excedentes** para montar uma validação complementar independente sem retirar `v2_takeoff_landing_01` do treino. Mantemos a validação histórica `i5_c_controlled` (`N = 602` a 20 Hz) idêntica entre V1 e V2.1, e registramos a necessidade de 1–2 novas sessões curtas Freestyle oficialmente aprovadas para futura validação complementar.",
        "",
        "---",
        "",
        "## 2. Comparação Global do Conjunto de Treinamento (`V1` vs `V2.1`, 20 Hz, `T = 1`)",
        "",
        f"- **Volume de treino:** `{n1:,}` amostras (`{d1:.2f} s` = `{d1/60:.2f} min`, 2 sessões, `113` batches/época com `B=64`) → **`{n2:,}` amostras** (`{d2:.2f} s` = `{d2/60:.2f} min`, 3 sessões, **`207` batches/época** com `B=64`) — ganho de **`+{n2-n1:,}` amostras (`+{(n2-n1)/n1*100:.2f}%`)**.",
        "",
        "### 2.1 Estatísticas descritivas e percentis por eixo (`V1` vs `V2.1`)",
        "",
        "| Conjunto | Eixo | Média | Mediana | DP | P01 | P05 | P25 | P50 | P75 | P95 | P99 |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for label, st in (("V1 Train", v1), ("V2.1 Train", v2)):
        for ax in TARGET_ORDER:
            a = st["per_axis"][ax]
            p = a["percentiles"]
            lines.append(
                f"| `{label}` | `{ax}` | {_f(a['mean'])} | {_f(a['median'])} | {_f(a['std'])} | "
                f"{_f(p['p01'], 3)} | {_f(p['p05'], 3)} | {_f(p['p25'], 3)} | {_f(p['p50'], 3)} | "
                f"{_f(p['p75'], 3)} | {_f(p['p95'], 3)} | {_f(p['p99'], 3)} |"
            )

    lines.extend([
        "",
        "### 2.2 Neutros, ativos, extremos, saturação e primeira diferença (`V1` vs `V2.1`)",
        "",
        "| Conjunto | Eixo | Neutro% | Ativo% | Ativo+% | Ativo-% | Extremo% | Sat. Baixa% | Sat. Alta% | Mean `|Δu|` | P95 `|Δu|` | `Δu==0`% | AC1 (50ms) | AC5 (250ms) | AC20 (1s) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for label, st in (("V1 Train", v1), ("V2.1 Train", v2)):
        for ax in TARGET_ORDER:
            a = st["per_axis"][ax]
            fd = a["first_diff"]
            ac = a["autocorrelation"]
            lines.append(
                f"| `{label}` | `{ax}` | {a['neutral_pct']:.2f} | {a['active_pct']:.2f} | "
                f"{a['active_pos_pct']:.2f} | {a['active_neg_pct']:.2f} | {a['extreme_pct']:.2f} | "
                f"{a['saturation_low_pct']:.2f} | {a['saturation_high_pct']:.2f} | "
                f"{_f(fd['mean_abs_diff'])} | {_f(fd['p95_abs_diff'])} | {fd['zero_diff_pct']:.2f} | "
                f"{_f(ac['1'], 3)} | {_f(ac['5'], 3)} | {_f(ac['20'], 3)} |"
            )

    lines.extend([
        "",
        "### 2.3 Estatísticas por sessão individual de treinamento (20 Hz)",
        "",
        "| Sessão | Amostras | Duração (s) | `thr` Méd/DP/Ativo%/≤0.05%/≥0.95% | `yaw` DP/Ativo% | `pitch` Méd/DP/Ativo% | `roll` DP/Ativo% | `r(thr, pit)` |",
        "|---|---:|---:|---|---|---|---|---:|",
    ])
    for sid, st in per_s.items():
        t = st["per_axis"]["throttle"]
        y = st["per_axis"]["yaw"]
        p = st["per_axis"]["pitch"]
        r = st["per_axis"]["roll"]
        lines.append(
            f"| `{sid}` | {st['n_samples']:,} | {st['effective_duration_s']:.2f} | "
            f"{t['mean']:.3f} / {t['std']:.3f} / {t['active_pct']:.1f}% / {t['saturation_low_pct']:.2f}% / {t['saturation_high_pct']:.1f}% | "
            f"{y['std']:.3f} / {y['active_pct']:.1f}% | {p['mean']:+.3f} / {p['std']:.3f} / {p['active_pct']:.1f}% | "
            f"{r['std']:.3f} / {r['active_pct']:.1f}% | {_f(st['throttle_pitch_pearson_r'], 3)} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 3. Cobertura de Throttle em Faixas Mutuamente Exclusivas (Sem Dupla Contagem)",
        "",
        "| Faixa (mutuamente exclusiva) | V1 Contagem | V1 % | `v2_takeoff_landing_01` Contagem | `v2_takeoff_landing_01` % | V2.1 Contagem | V2.1 % | Δ V2.1 − V1 (p.p.) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    new_s = per_s.get("v2_takeoff_landing_01")
    for label, interval in THROTTLE_BAND_SPECS:
        b1 = v1["throttle_bands"][label]
        b2 = v2["throttle_bands"][label]
        bn = new_s["throttle_bands"][label] if new_s else {"count": 0, "pct": 0.0}
        diff_pp = b2["pct"] - b1["pct"]
        lines.append(
            f"| `{interval}` | {b1['count']:,} | {b1['pct']:.2f}% | {bn['count']:,} | {bn['pct']:.2f}% | "
            f"{b2['count']:,} | {b2['pct']:.2f}% | {diff_pp:+.2f} |"
        )
    lines.append(
        f"| **Total verificado (100,00%)** | **{n1:,}** | **100,00%** | "
        f"**{new_s['n_samples'] if new_s else 0:,}** | **100,00%** | **{n2:,}** | **100,00%** | **0,00** |"
    )

    t1 = v1["throttle_band_transitions"]
    t2 = v2["throttle_band_transitions"]
    lines.extend([
        "",
        "### 3.1 Transições entre faixas de throttle (intrassegmento, passo de 50 ms)",
        "",
        f"- **V1 Train:** `{t1['band_change_count']:,}` mudanças de faixa em `{t1['total_transitions']:,}` passos (`{t1['band_change_pct']:.2f}%`; subida: `{t1['upward_band_transitions']}`, descida: `{t1['downward_band_transitions']}`, saltos ≥ 2 faixas: `{t1['large_jump_ge2_bands_count']}`).",
        f"- **V2.1 Train:** `{t2['band_change_count']:,}` mudanças de faixa em `{t2['total_transitions']:,}` passos (`{t2['band_change_pct']:.2f}%`; subida: `{t2['upward_band_transitions']}`, descida: `{t2['downward_band_transitions']}`, saltos ≥ 2 faixas: `{t2['large_jump_ge2_bands_count']}`).",
        "",
        "### 3.2 Duração e frequência de pulsos de throttle (intrassegmento, sem rótulo semântico)",
        "",
        "| Regime de Sinal | V1 Pulsos (pulsos/min) | V1 Duração Méd / Med / P95 (s) | V2.1 Pulsos (pulsos/min) | V2.1 Duração Méd / Med / P95 (s) |",
        "|---|---:|---|---:|---|",
    ])
    for rk, rlbl in (
        ("low_le_0_05", "Throttle ≤ 0,05"),
        ("below_center_lt_0_45", "Throttle < 0,45"),
        ("above_center_gt_0_55", "Throttle > 0,55"),
        ("high_sat_ge_0_95", "Throttle ≥ 0,95"),
    ):
        p1 = v1["throttle_pulses"][rk]
        p2 = v2["throttle_pulses"][rk]
        lines.append(
            f"| `{rlbl}` | {p1['pulse_count']} ({p1['pulses_per_min']:.2f}/min) | "
            f"{_f(p1['mean_duration_s'], 2)} / {_f(p1['median_duration_s'], 2)} / {_f(p1['p95_duration_s'], 2)} | "
            f"{p2['pulse_count']} ({p2['pulses_per_min']:.2f}/min) | "
            f"{_f(p2['mean_duration_s'], 2)} / {_f(p2['median_duration_s'], 2)} / {_f(p2['p95_duration_s'], 2)} |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 4. Distribuição Conjunta e Correlações (`throttle × pitch` e Defasagens)",
        "",
        f"- **Correlação instantânea `r(throttle, pitch)`:** V1 = `{_f(v1['throttle_pitch_pearson_r'], 4)}` → V2.1 = `{_f(v2['throttle_pitch_pearson_r'], 4)}`.",
        f"- **Eixos bipolares simultaneamente ativos (0 / 1 / 2 / 3 eixos):**",
        f"  - V1: `{v1['joint_distribution']['active_bipolar_count_pct']}`",
        f"  - V2.1: `{v2['joint_distribution']['active_bipolar_count_pct']}`",
        "",
        "### Correlação cruzada `corr(throttle[t], pitch[t + lag])`",
        "",
        "| Lag (passos @ 20 Hz / ms) | V1 `r` | V2.1 `r` |",
        "|---|---:|---:|",
    ])
    for lag in CROSSCORR_LAGS:
        c1 = v1["cross_correlation"]["throttle_vs_pitch_lag_y"].get(str(lag))
        c2 = v2["cross_correlation"]["throttle_vs_pitch_lag_y"].get(str(lag))
        lines.append(f"| `{lag:+d}` (`{lag * 50:+d} ms`) | {_f(c1, 4)} | {_f(c2, 4)} |")

    lines.extend([
        "",
        "### Top 10 combinações conjuntas (`throttle × bipolares ativos`) em V2.1",
        "",
        "| Combinação | Contagem V2.1 | % V2.1 |",
        "|---|---:|---:|",
    ])
    for item in v2["joint_distribution"]["top_joint_combos"][:10]:
        lines.append(f"| `{item['combo']}` | {item['count']:,} | {item['pct']:.2f}% |")

    lines.extend([
        "",
        "### Gráficos comparativos gerados (SVG individuais)",
        "",
        *[f"- `experiments/behavioral_cloning/BC-01/v2_1_dataset_analysis/plots/{fn}`" for fn in payload["plots"]],
    ])
    return "\n".join(lines) + "\n"


__all__ = [
    "AUTOCORR_LAGS",
    "CROSSCORR_LAGS",
    "THROTTLE_BAND_LABELS",
    "THROTTLE_BAND_SPECS",
    "analyze_command_population",
    "assign_throttle_band_indices",
    "build_sessions_inventory",
    "load_snapshot_split_records",
    "render_dataset_comparison_md",
    "run_v1_vs_v2_1_dataset_comparison",
]
