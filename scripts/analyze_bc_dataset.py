#!/usr/bin/env python3
"""Read-only scientific and computational assessment of the NeuroPilot BC dataset (E05-I1).

Strictly read-only:
- Does NOT modify sessions, metadata, annotations, approvals, or trash.
- Uses official contracts (`catalog`, `validate_session`, `iter_eligible_segments`, `segments`).
- Runs inside `.venv` with zero external dependencies beyond `pyarrow`, `neuropilot`, and `ffmpeg`.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import sys
import time
from typing import Any

# Ensure `src/` is importable when invoked directly from repo root
REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import pyarrow.parquet as pq  # noqa: E402

from neuropilot.explorer import catalog  # noqa: E402
from neuropilot.recorder import segments as seg  # noqa: E402
from neuropilot.recorder.config import ControllerCalibration, SessionPaths  # noqa: E402
from neuropilot.recorder.validator import iter_eligible_segments, validate_session  # noqa: E402

AXES = ("throttle", "yaw", "pitch", "roll")
TARGET_FREQS_HZ = (60, 30, 20, 15, 10)
RESOLUTIONS = ((160, 90), (224, 126), (320, 180), (640, 360))
SEQ_LENGTHS = (1, 4, 8, 16)
BATCH_SIZES = (16, 32, 64, 128)
AUTOCORR_LAGS = (1, 2, 3, 5, 10, 15, 30, 60)

# Sessions from Stage E03 I5 that were hardware/axis verification tests, not pilot flight demos.
DIAGNOSTIC_TEST_SESSIONS = frozenset({
    "i5_a_idle_r2",
    "i5_b_axes",
    "i5_b_axes_r2",
    "i5_b_roll",
})


def quantile_sorted(vals: list[float], q: float) -> float | None:
    if not vals:
        return None
    if len(vals) == 1:
        return float(vals[0])
    pos = (len(vals) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(vals[lo])
    return float(vals[lo] + (vals[hi] - vals[lo]) * (pos - lo))


def compute_axis_stats(
    values: list[float],
    axis: str,
    segment_slices: list[tuple[int, int]],
    capture_ns: list[int],
) -> dict[str, Any]:
    n = len(values)
    if n == 0:
        return {"count": 0}
    svals = sorted(values)
    mean = sum(values) / n
    var = sum((x - mean) ** 2 for x in values) / n
    std = math.sqrt(max(0.0, var))
    if std > 1e-12:
        skew = (sum((x - mean) ** 3 for x in values) / n) / (std**3)
        kurt_excess = (sum((x - mean) ** 4 for x in values) / n) / (std**4) - 3.0
    else:
        skew = 0.0
        kurt_excess = 0.0

    low = 0.0 if axis == "throttle" else -1.0
    high = 1.0
    span = high - low

    # 10-bin and 20-bin histograms
    def hist(bins: int) -> list[dict[str, Any]]:
        counts = [0] * bins
        for x in values:
            idx = int(((x - low) / span) * bins)
            if idx < 0:
                idx = 0
            elif idx >= bins:
                idx = bins - 1
            counts[idx] += 1
        out = []
        for i, c in enumerate(counts):
            out.append({
                "lo": round(low + i * span / bins, 4),
                "hi": round(low + (i + 1) * span / bins, 4),
                "count": c,
                "pct": round(100.0 * c / n, 3),
            })
        return out

    # Neutral / active / saturation definitions
    if axis == "throttle":
        # CRITICAL: For throttle in [0, 1], 0.5 is mid-power/hover, NOT zero power!
        low_idle_05 = sum(1 for x in values if x <= 0.05)
        low_idle_10 = sum(1 for x in values if x <= 0.10)
        mid_band_05 = sum(1 for x in values if 0.45 <= x <= 0.55)
        mid_band_02 = sum(1 for x in values if 0.48 <= x <= 0.52)
        active_power = sum(1 for x in values if x > 0.05)
        above_mid = sum(1 for x in values if x > 0.55)
        below_mid_powered = sum(1 for x in values if 0.05 < x < 0.45)
        sat_low_02 = sum(1 for x in values if x <= 0.02)
        sat_high_02 = sum(1 for x in values if x >= 0.98)
        sat_high_05 = sum(1 for x in values if x >= 0.95)
        sat_exact = sum(1 for x in values if x <= 1e-6 or x >= 1.0 - 1e-6)
        activity = {
            "low_idle_le_0.05_pct": round(100.0 * low_idle_05 / n, 3),
            "low_idle_le_0.10_pct": round(100.0 * low_idle_10 / n, 3),
            "mid_band_0.45_0.55_pct": round(100.0 * mid_band_05 / n, 3),
            "mid_band_0.48_0.52_pct": round(100.0 * mid_band_02 / n, 3),
            "active_powered_gt_0.05_pct": round(100.0 * active_power / n, 3),
            "below_mid_powered_0.05_0.45_pct": round(100.0 * below_mid_powered / n, 3),
            "above_mid_gt_0.55_pct": round(100.0 * above_mid / n, 3),
            "sat_low_le_0.02_pct": round(100.0 * sat_low_02 / n, 3),
            "sat_high_ge_0.98_pct": round(100.0 * sat_high_02 / n, 3),
            "sat_high_ge_0.95_pct": round(100.0 * sat_high_05 / n, 3),
            "sat_any_0.02_pct": round(100.0 * (sat_low_02 + sat_high_02) / n, 3),
            "sat_exact_bounds_pct": round(100.0 * sat_exact / n, 3),
        }
    else:
        neu_02 = sum(1 for x in values if abs(x) <= 0.02)
        neu_05 = sum(1 for x in values if abs(x) <= 0.05)
        neu_10 = sum(1 for x in values if abs(x) <= 0.10)
        pos_05 = sum(1 for x in values if x > 0.05)
        neg_05 = sum(1 for x in values if x < -0.05)
        sat_neg_05 = sum(1 for x in values if x <= -0.95)
        sat_pos_05 = sum(1 for x in values if x >= 0.95)
        sat_any_02 = sum(1 for x in values if x <= -0.96 or x >= 0.96)
        sat_exact = sum(1 for x in values if abs(x) >= 1.0 - 1e-6)
        activity = {
            "neutral_abs_le_0.02_pct": round(100.0 * neu_02 / n, 3),
            "neutral_abs_le_0.05_pct": round(100.0 * neu_05 / n, 3),
            "neutral_abs_le_0.10_pct": round(100.0 * neu_10 / n, 3),
            "active_abs_gt_0.02_pct": round(100.0 * (n - neu_02) / n, 3),
            "active_abs_gt_0.05_pct": round(100.0 * (n - neu_05) / n, 3),
            "positive_gt_0.05_pct": round(100.0 * pos_05 / n, 3),
            "negative_lt_neg0.05_pct": round(100.0 * neg_05 / n, 3),
            "sat_neg_le_neg0.95_pct": round(100.0 * sat_neg_05 / n, 3),
            "sat_pos_ge_0.95_pct": round(100.0 * sat_pos_05 / n, 3),
            "sat_any_0.02span_pct": round(100.0 * sat_any_02 / n, 3),
            "sat_exact_bounds_pct": round(100.0 * sat_exact / n, 3),
        }

    # Temporal variation within continuous segments only
    abs_diffs: list[float] = []
    zero_diffs = 0
    total_abs_diff = 0.0
    total_dt_s = 0.0
    for start, end in segment_slices:
        for i in range(start + 1, end):
            dt_ns = capture_ns[i] - capture_ns[i - 1]
            if dt_ns <= 0:
                continue
            d = abs(values[i] - values[i - 1])
            abs_diffs.append(d)
            total_abs_diff += d
            total_dt_s += dt_ns / 1e9
            if d == 0.0:
                zero_diffs += 1
    abs_diffs_sorted = sorted(abs_diffs)
    n_pairs = len(abs_diffs)

    # Autocorrelation strictly within continuous segments
    autocorr: dict[str, float | None] = {}
    for lag in AUTOCORR_LAGS:
        xs: list[float] = []
        ys: list[float] = []
        for start, end in segment_slices:
            if end - start > lag:
                for i in range(start + lag, end):
                    xs.append(values[i - lag])
                    ys.append(values[i])
        if len(xs) < 2:
            autocorr[f"lag_{lag}"] = None
            continue
        mx = sum(xs) / len(xs)
        my = sum(ys) / len(ys)
        num = sum((a - mx) * (b - my) for a, b in zip(xs, ys))
        dx = math.sqrt(sum((a - mx) ** 2 for a in xs))
        dy = math.sqrt(sum((b - my) ** 2 for b in ys))
        autocorr[f"lag_{lag}"] = round(num / (dx * dy), 6) if dx > 1e-12 and dy > 1e-12 else None

    return {
        "count": n,
        "mean": round(mean, 6),
        "median": round(quantile_sorted(svals, 0.50), 6),
        "std": round(std, 6),
        "min": round(svals[0], 6),
        "max": round(svals[-1], 6),
        "skewness": round(skew, 4),
        "excess_kurtosis": round(kurt_excess, 4),
        "percentiles": {
            f"p{int(p * 100):02d}": round(quantile_sorted(svals, p), 6)
            for p in (0.01, 0.05, 0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99)
        },
        "activity": activity,
        "temporal_variation": {
            "pairs": n_pairs,
            "mean_abs_diff": round(total_abs_diff / n_pairs, 6) if n_pairs else None,
            "median_abs_diff": round(quantile_sorted(abs_diffs_sorted, 0.50), 6) if n_pairs else None,
            "p95_abs_diff": round(quantile_sorted(abs_diffs_sorted, 0.95), 6) if n_pairs else None,
            "p99_abs_diff": round(quantile_sorted(abs_diffs_sorted, 0.99), 6) if n_pairs else None,
            "max_abs_diff": round(abs_diffs_sorted[-1], 6) if n_pairs else None,
            "zero_diff_pct": round(100.0 * zero_diffs / n_pairs, 3) if n_pairs else None,
            "mean_speed_units_per_s": round(total_abs_diff / total_dt_s, 4) if total_dt_s > 0 else None,
        },
        "autocorrelation": autocorr,
        "histogram_10": hist(10),
    }


def compute_combinations(rows: list[dict[str, float]], tol: float = 0.05) -> dict[str, Any]:
    n = len(rows)
    if n == 0:
        return {}
    bipolar_combos: Counter[str] = Counter()
    full_combos: Counter[str] = Counter()
    active_bipolar_count: Counter[int] = Counter()
    for r in rows:
        b_active = [ax for ax in ("yaw", "pitch", "roll") if abs(r[ax]) > tol]
        active_bipolar_count[len(b_active)] += 1
        b_key = " + ".join(b_active) if b_active else "none_bipolar_neutral"
        bipolar_combos[b_key] += 1

        t_state = "throttle_idle(<=0.05)" if r["throttle"] <= 0.05 else (
            "throttle_mid(0.45-0.55)" if 0.45 <= r["throttle"] <= 0.55 else (
                "throttle_high(>0.55)" if r["throttle"] > 0.55 else "throttle_low(0.05-0.45)"
            )
        )
        full_key = f"{t_state} | {b_key}"
        full_combos[full_key] += 1

    return {
        "tolerance": tol,
        "bipolar_active_count_pct": {
            str(k): round(100.0 * active_bipolar_count[k] / n, 3) for k in range(4)
        },
        "bipolar_combinations_pct": {
            k: round(100.0 * v / n, 3) for k, v in bipolar_combos.most_common()
        },
        "throttle_x_bipolar_top15_pct": {
            k: round(100.0 * v / n, 3) for k, v in full_combos.most_common(15)
        },
    }


def compute_control_inferred_behaviors(
    rows: list[dict[str, float]],
    capture_ns: list[int],
    segment_slices: list[tuple[int, int]],
) -> dict[str, Any]:
    """Heuristic behavioral indicators inferred purely from control signals (NOT ground truth)."""
    n = len(rows)
    if n == 0:
        return {}

    low_thr_frames = sum(1 for r in rows if r["throttle"] <= 0.05)
    high_thr_frames = sum(1 for r in rows if r["throttle"] >= 0.65)
    low_flight_thr = sum(1 for r in rows if 0.05 < r["throttle"] <= 0.35)
    fwd_pitch_frames = sum(1 for r in rows if r["pitch"] >= 0.10 and r["throttle"] > 0.25)
    back_pitch_frames = sum(1 for r in rows if r["pitch"] <= -0.10 and r["throttle"] > 0.25)
    yaw_left_frames = sum(1 for r in rows if r["yaw"] <= -0.10 and r["throttle"] > 0.25)
    yaw_right_frames = sum(1 for r in rows if r["yaw"] >= 0.10 and r["throttle"] > 0.25)
    roll_left_frames = sum(1 for r in rows if r["roll"] <= -0.10 and r["throttle"] > 0.25)
    roll_right_frames = sum(1 for r in rows if r["roll"] >= 0.10 and r["throttle"] > 0.25)
    coord_turn_frames = sum(
        1 for r in rows if abs(r["yaw"]) >= 0.10 and abs(r["roll"]) >= 0.10 and r["throttle"] > 0.25
    )

    # Detect throttle ramp-up candidates (potential takeoffs: sustained <=0.10 followed by >=0.35 within 2s)
    takeoff_candidates: list[dict[str, Any]] = []
    landing_candidates: list[dict[str, Any]] = []
    abrupt_spikes = 0

    for start, end in segment_slices:
        # Look for transitions with 1.5s window (~90 frames)
        cooldown_until = start
        for i in range(start, end):
            if i >= cooldown_until and rows[i]["throttle"] <= 0.10:
                # Check if within next 2.0s throttle climbs >= 0.40 and stays >= 0.35 for >= 0.5s
                j = i + 1
                reached = None
                while j < end and (capture_ns[j] - capture_ns[i]) <= 2_500_000_000:
                    if rows[j]["throttle"] >= 0.40:
                        reached = j
                        break
                    j += 1
                if reached is not None:
                    # Check sustained >= 0.35 for next 30 frames (0.5s)
                    k_end = min(end, reached + 30)
                    if k_end - reached >= 15 and all(rows[k]["throttle"] >= 0.35 for k in range(reached, k_end)):
                        takeoff_candidates.append({
                            "start_frame": i,
                            "reached_frame": reached,
                            "elapsed_s": round((capture_ns[i] - capture_ns[0]) / 1e9, 2),
                            "thr_start": round(rows[i]["throttle"], 3),
                            "thr_reached": round(rows[reached]["throttle"], 3),
                        })
                        cooldown_until = reached + 120

        # Potential landing/cutoff: sustained >= 0.35 for 1s followed by drop to <= 0.08 for >= 0.5s
        cooldown_until = start
        for i in range(start + 30, end - 30):
            if i >= cooldown_until and rows[i]["throttle"] >= 0.35:
                if all(rows[k]["throttle"] >= 0.30 for k in range(i - 30, i)):
                    j = i + 1
                    dropped = None
                    while j < end and (capture_ns[j] - capture_ns[i]) <= 2_500_000_000:
                        if rows[j]["throttle"] <= 0.08:
                            dropped = j
                            break
                        j += 1
                    if dropped is not None:
                        k_end = min(end, dropped + 30)
                        if k_end - dropped >= 15 and all(rows[k]["throttle"] <= 0.10 for k in range(dropped, k_end)):
                            landing_candidates.append({
                                "start_frame": i,
                                "dropped_frame": dropped,
                                "elapsed_s": round((capture_ns[i] - capture_ns[0]) / 1e9, 2),
                            })
                            cooldown_until = dropped + 120

        for i in range(start + 1, end):
            step = math.sqrt(sum((rows[i][ax] - rows[i - 1][ax]) ** 2 for ax in AXES))
            if step >= 0.35:
                abrupt_spikes += 1

    return {
        "low_throttle_le_0.05_pct": round(100.0 * low_thr_frames / n, 2),
        "high_throttle_ge_0.65_pct": round(100.0 * high_thr_frames / n, 2),
        "low_flight_throttle_0.05_0.35_pct": round(100.0 * low_flight_thr / n, 2),
        "forward_pitch_ge_0.10_pct": round(100.0 * fwd_pitch_frames / n, 2),
        "backward_pitch_le_neg0.10_pct": round(100.0 * back_pitch_frames / n, 2),
        "yaw_left_le_neg0.10_pct": round(100.0 * yaw_left_frames / n, 2),
        "yaw_right_ge_0.10_pct": round(100.0 * yaw_right_frames / n, 2),
        "roll_left_le_neg0.10_pct": round(100.0 * roll_left_frames / n, 2),
        "roll_right_ge_0.10_pct": round(100.0 * roll_right_frames / n, 2),
        "coordinated_turn_pct": round(100.0 * coord_turn_frames / n, 2),
        "takeoff_ramp_candidates": takeoff_candidates,
        "throttle_cutoff_or_landing_candidates": landing_candidates,
        "abrupt_4d_step_ge_0.35_count": abrupt_spikes,
    }


def compute_resampling_counts(
    capture_ns: list[int],
    segment_slices: list[tuple[int, int]],
) -> dict[str, dict[str, int]]:
    """Estimate kept samples at target Hz using real timestamps without crossing segment boundaries.

    Reports two rules:
    - `nearest_grid` (tolerance = 0.5 * 1/60 s = 8.333 ms): avoids dropping nominal 60 Hz frames
      when actual inter-frame jitter is e.g. 16.65 ms vs 16.667 ms.
    - `strict_min_dt` (dt >= 1e9 / hz): conservative lower bound.
    """
    half_60_ns = round(1e9 / 120.0)  # 8.333 ms
    res: dict[str, dict[str, int]] = {}
    for hz in TARGET_FREQS_HZ:
        target_dt_ns = round(1e9 / hz)
        strict_count = 0
        grid_count = 0
        for start, end in segment_slices:
            if start >= end:
                continue
            # Strict
            last_s = capture_ns[start]
            strict_count += 1
            for i in range(start + 1, end):
                if capture_ns[i] - last_s >= target_dt_ns:
                    strict_count += 1
                    last_s = capture_ns[i]
            # Nearest-grid (nominal 60 Hz frame-aligned tolerance)
            if hz == 60:
                grid_count += (end - start)
            else:
                last_g = capture_ns[start]
                grid_count += 1
                tol_dt = max(1, target_dt_ns - half_60_ns)
                for i in range(start + 1, end):
                    if capture_ns[i] - last_g >= tol_dt:
                        grid_count += 1
                        last_g = capture_ns[i]
        res[f"{hz}Hz"] = {
            "nearest_grid_samples": grid_count,
            "strict_min_dt_samples": strict_count,
        }
    return res


def compute_ffmpeg_consecutive_ssim(video_path: Path, scale: str = "160:90") -> dict[str, Any]:
    """Compute consecutive-frame SSIM using FFmpeg C filter (fast, exact on scaled stream)."""
    cmd = [
        "ffmpeg", "-nostdin", "-y", "-v", "error", "-threads", "0",
        "-i", str(video_path),
        "-vf",
        f"scale={scale},split[a][b];[a]trim=start_frame=1,setpts=PTS-STARTPTS[a1];"
        f"[b]setpts=PTS-STARTPTS[b1];[a1][b1]ssim=stats_file=-",
        "-f", "null", "-",
    ]
    t0 = time.monotonic()
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    elapsed = time.monotonic() - t0
    if proc.returncode != 0:
        return {"error": proc.stderr.strip()[:400], "elapsed_s": round(elapsed, 2)}

    vals: list[float] = []
    for line in proc.stdout.splitlines():
        # Format: n:1 Y:0.973373 U:0.996670 V:0.997480 All:0.981274 (17.275456)
        idx = line.find("All:")
        if idx == -1:
            continue
        rest = line[idx + 4 :].split()[0]
        try:
            vals.append(float(rest))
        except ValueError:
            continue
    if not vals:
        return {"count": 0, "elapsed_s": round(elapsed, 2)}
    svals = sorted(vals)
    n = len(vals)
    return {
        "pairs": n,
        "scale": scale,
        "elapsed_s": round(elapsed, 2),
        "mean": round(sum(vals) / n, 6),
        "median": round(quantile_sorted(svals, 0.50), 6),
        "p05": round(quantile_sorted(svals, 0.05), 6),
        "p10": round(quantile_sorted(svals, 0.10), 6),
        "p25": round(quantile_sorted(svals, 0.25), 6),
        "p75": round(quantile_sorted(svals, 0.75), 6),
        "p95": round(quantile_sorted(svals, 0.95), 6),
        "min": round(svals[0], 6),
        "max": round(svals[-1], 6),
        "ge_0.999_pct": round(100.0 * sum(1 for v in vals if v >= 0.999) / n, 3),
        "ge_0.99_pct": round(100.0 * sum(1 for v in vals if v >= 0.99) / n, 3),
        "ge_0.98_pct": round(100.0 * sum(1 for v in vals if v >= 0.98) / n, 3),
        "ge_0.95_pct": round(100.0 * sum(1 for v in vals if v >= 0.95) / n, 3),
        "ge_0.90_pct": round(100.0 * sum(1 for v in vals if v >= 0.90) / n, 3),
    }


def compute_pixel_correlation_sample(
    video_path: Path, max_frames: int = 1200, width: int = 32, height: int = 18
) -> dict[str, Any]:
    """Compute consecutive-frame RGB pixel Pearson correlation and L1 MAE (0..255) via FFmpeg pipe."""
    cmd = [
        "ffmpeg", "-nostdin", "-v", "error", "-threads", "0",
        "-i", str(video_path),
        "-vf", f"scale={width}:{height}",
        "-frames:v", str(max_frames),
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False)
    if proc.returncode != 0:
        return {"error": proc.stderr.decode(errors="replace")[:300]}
    raw = proc.stdout
    frame_bytes = width * height * 3
    n_frames = len(raw) // frame_bytes
    if n_frames < 2:
        return {"pairs": 0}

    corrs: list[float] = []
    maes: list[float] = []
    prev = raw[0:frame_bytes]
    for i in range(1, n_frames):
        cur = raw[i * frame_bytes : (i + 1) * frame_bytes]
        s_abs = 0
        sx = sy = sxx = syy = sxy = 0
        for a, b in zip(prev, cur):
            s_abs += abs(a - b)
            sx += a
            sy += b
            sxx += a * a
            syy += b * b
            sxy += a * b
        maes.append(s_abs / frame_bytes)
        num = frame_bytes * sxy - sx * sy
        den_x = frame_bytes * sxx - sx * sx
        den_y = frame_bytes * syy - sy * sy
        if den_x > 0 and den_y > 0:
            corrs.append(num / math.sqrt(den_x * den_y))
        elif s_abs == 0:
            corrs.append(1.0)
        prev = cur

    s_corrs = sorted(corrs)
    s_maes = sorted(maes)
    return {
        "sampled_frames": n_frames,
        "pairs": len(maes),
        "scale": f"{width}x{height}",
        "pearson_mean": round(sum(corrs) / len(corrs), 6) if corrs else None,
        "pearson_median": round(quantile_sorted(s_corrs, 0.50), 6) if corrs else None,
        "pearson_p05": round(quantile_sorted(s_corrs, 0.05), 6) if corrs else None,
        "mae_0_255_mean": round(sum(maes) / len(maes), 4),
        "mae_0_255_median": round(quantile_sorted(s_maes, 0.50), 4),
        "mae_0_255_p05": round(quantile_sorted(s_maes, 0.05), 4),
        "mae_0_255_p95": round(quantile_sorted(s_maes, 0.95), 4),
        "near_identical_mae_lt_2_pct": round(100.0 * sum(1 for m in maes if m < 2.0) / len(maes), 3),
        "near_identical_mae_lt_5_pct": round(100.0 * sum(1 for m in maes if m < 5.0) / len(maes), 3),
    }


def benchmark_video_decoding(video_path: Path, num_frames: int) -> dict[str, Any]:
    """Benchmark FFmpeg decoding speeds on a real session video."""
    tests = {
        "cpu_decode_1080p_null": [
            "ffmpeg", "-nostdin", "-y", "-v", "error", "-threads", "0",
            "-i", str(video_path), "-f", "null", "-",
        ],
        "cuda_decode_1080p_null": [
            "ffmpeg", "-nostdin", "-y", "-v", "error", "-hwaccel", "cuda",
            "-i", str(video_path), "-f", "null", "-",
        ],
    }
    for w, h in RESOLUTIONS:
        tests[f"cpu_decode_rgb24_{w}x{h}"] = [
            "ffmpeg", "-nostdin", "-y", "-v", "error", "-threads", "0",
            "-i", str(video_path), "-vf", f"scale={w}:{h}",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "/dev/null",
        ]
    results: dict[str, Any] = {"video": str(video_path.relative_to(REPO_ROOT)), "frames": num_frames}
    for name, cmd in tests.items():
        t0 = time.monotonic()
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        dt = time.monotonic() - t0
        results[name] = {
            "ok": proc.returncode == 0,
            "elapsed_s": round(dt, 3),
            "fps": round(num_frames / dt, 1) if dt > 0 else None,
            "stderr_snippet": proc.stderr.strip()[:200] if proc.returncode != 0 else None,
        }
    return results


def estimate_storage_and_batches(frame_counts: dict[str, int]) -> dict[str, Any]:
    """Compute exact storage and batch memory footprints for target 16:9 resolutions."""
    storage_estimates = {}
    for w, h in RESOLUTIONS:
        key = f"{w}x{h}"
        bytes_u8 = w * h * 3
        bytes_f32 = w * h * 3 * 4
        per_pop = {}
        for pop_name, n in frame_counts.items():
            raw_u8_mb = n * bytes_u8 / (1024**2)
            raw_f32_mb = n * bytes_f32 / (1024**2)
            # Typical empirical compression ratios for 16:9 game frames (conservative range):
            # JPEG Q90: ~0.08–0.15x of raw RGB24; WebP Q85: ~0.05–0.10x; PNG lossless: ~0.40–0.65x
            per_pop[pop_name] = {
                "frames": n,
                "raw_rgb_uint8_mib": round(raw_u8_mb, 2),
                "raw_rgb_float32_mib": round(raw_f32_mb, 2),
                "jpeg_q90_est_mib_range": [round(raw_u8_mb * 0.08, 2), round(raw_u8_mb * 0.15, 2)],
                "webp_q85_est_mib_range": [round(raw_u8_mb * 0.05, 2), round(raw_u8_mb * 0.10, 2)],
                "png_lossless_est_mib_range": [round(raw_u8_mb * 0.40, 2), round(raw_u8_mb * 0.65, 2)],
            }
        storage_estimates[key] = {
            "width": w,
            "height": h,
            "aspect_ratio": round(w / h, 4),
            "bytes_per_frame_rgb_uint8": bytes_u8,
            "bytes_per_frame_rgb_float32": bytes_f32,
            "by_population": per_pop,
        }

    batch_estimates = {}
    for w, h in RESOLUTIONS:
        res_key = f"{w}x{h}"
        res_tbl = {}
        for t in SEQ_LENGTHS:
            t_tbl = {}
            for b in BATCH_SIZES:
                elems = b * t * 3 * h * w
                t_tbl[f"B={b}"] = {
                    "input_uint8_mib": round(elems * 1 / (1024**2), 2),
                    "input_fp16_mib": round(elems * 2 / (1024**2), 2),
                    "input_fp32_mib": round(elems * 4 / (1024**2), 2),
                }
            res_tbl[f"T={t}"] = t_tbl
        batch_estimates[res_key] = res_tbl

    return {"storage": storage_estimates, "batches_input_tensor_only": batch_estimates}


def inspect_compute_environment() -> dict[str, Any]:
    import importlib.util

    pkgs = {}
    for pkg in ("torch", "torchvision", "numpy", "scipy", "pandas", "pyarrow", "cv2", "PIL", "av", "decord", "sklearn"):
        spec = importlib.util.find_spec(pkg)
        if spec is None:
            pkgs[pkg] = None
        else:
            mod = __import__(pkg)
            info: dict[str, Any] = {"version": getattr(mod, "__version__", "installed")}
            if pkg == "torch":
                info["cuda_available"] = bool(mod.cuda.is_available())
                info["cuda_version"] = mod.version.cuda
            pkgs[pkg] = info

    def run_cmd(cmd: list[str]) -> str | None:
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=10)
            return p.stdout.strip() if p.returncode == 0 else None
        except Exception:
            return None

    disk = shutil.disk_usage(REPO_ROOT)
    return {
        "python_version": platform.python_version(),
        "python_executable": sys.executable,
        "packages": pkgs,
        "nvidia_smi": run_cmd([
            "nvidia-smi",
            "--query-gpu=name,driver_version,memory.total,memory.used,memory.free",
            "--format=csv,noheader",
        ]),
        "ram_free_h": run_cmd(["free", "-h"]),
        "disk_gib": {
            "total": round(disk.total / (1024**3), 2),
            "used": round(disk.used / (1024**3), 2),
            "free": round(disk.free / (1024**3), 2),
        },
        "ffmpeg_version": (run_cmd(["ffmpeg", "-version"]) or "").splitlines()[0] if shutil.which("ffmpeg") else None,
        "ffmpeg_hwaccels": (run_cmd(["ffmpeg", "-hwaccels"]) or "").splitlines()[1:] if shutil.which("ffmpeg") else [],
    }


def analyze_session(
    root: Path,
    detail: catalog.Details,
    *,
    full_validation: bool = True,
    run_ssim: bool = True,
) -> tuple[dict[str, Any], list[dict[str, float]], list[int], list[tuple[int, int]]]:
    sdir = root / detail.session_id
    paths = SessionPaths(sdir)
    meta = json.loads(paths.metadata.read_text(encoding="utf-8")) if paths.metadata.exists() else {}
    report = json.loads(paths.quality_report.read_text(encoding="utf-8")) if paths.quality_report.exists() else {}
    evidence = json.loads(paths.capture_evidence.read_text(encoding="utf-8")) if paths.capture_evidence.exists() else {}
    edit_manifest = seg.load(paths) if paths.edit_manifest.exists() else None

    # Full verification using official validator + iter_eligible_segments
    verified_eligible = None
    verified_eligible_frames = None
    verified_segments: list[list[int]] = []
    validation_time_s = None
    validation_error = None

    if full_validation:
        t0 = time.monotonic()
        try:
            vrep = validate_session(sdir)
            verified_eligible = bool(vrep.get("eligible_for_training"))
            if verified_eligible:
                verified_segments = list(iter_eligible_segments(sdir))
                verified_eligible_frames = sum(len(s) for s in verified_segments)
            else:
                verified_eligible_frames = 0
        except Exception as exc:
            verified_eligible = False
            verified_eligible_frames = 0
            validation_error = f"{type(exc).__name__}: {exc}"
        validation_time_s = round(time.monotonic() - t0, 3)

    # Read frames.parquet and dataset.parquet for eligible/valid rows
    ftable = pq.read_table(
        paths.frames,
        columns=["frame_id", "capture_ns", "pts_ns", "valid", "frame_interval_ns", "duplicate_frame", "gap_detected", "timestamp_regression"],
    )
    dtable = pq.read_table(
        paths.dataset,
        columns=["frame_id", "capture_ns", "delta_ns", "control_age_ms", "throttle", "yaw", "pitch", "roll", "valid"],
    )

    f_id = ftable["frame_id"].to_pylist()
    f_cap = ftable["capture_ns"].to_pylist()
    f_int = ftable["frame_interval_ns"].to_pylist()
    f_dup = ftable["duplicate_frame"].to_pylist()
    f_gap = ftable["gap_detected"].to_pylist()
    f_reg = ftable["timestamp_regression"].to_pylist()

    d_valid = dtable["valid"].to_pylist()
    d_delta = dtable["delta_ns"].to_pylist()
    d_age = dtable["control_age_ms"].to_pylist()
    d_thr = dtable["throttle"].to_pylist()
    d_yaw = dtable["yaw"].to_pylist()
    d_pit = dtable["pitch"].to_pylist()
    d_rol = dtable["roll"].to_pylist()

    # Determine segments to analyze (using verified_segments if available, else edit_manifest + valid)
    if verified_segments:
        seg_id_lists = verified_segments
    else:
        boundaries = seg.starts(paths)
        seg_id_lists = []
        run: list[int] = []
        for idx, ok in enumerate(d_valid):
            if not ok:
                if run:
                    seg_id_lists.append(run)
                    run = []
                continue
            if run and (idx != run[-1] + 1 or idx in boundaries):
                seg_id_lists.append(run)
                run = []
            run.append(idx)
        if run:
            seg_id_lists.append(run)

    # Build flat arrays + segment slices for stats
    rows: list[dict[str, float]] = []
    cap_ns: list[int] = []
    segment_slices: list[tuple[int, int]] = []
    intervals_ms: list[float] = []
    deltas_ms: list[float] = []
    ages_ms: list[float] = []
    dup_count = 0
    gap_count = 0
    reg_count = 0

    for id_list in seg_id_lists:
        s_start = len(rows)
        for pos, fid in enumerate(id_list):
            rows.append({
                "throttle": float(d_thr[fid]),
                "yaw": float(d_yaw[fid]),
                "pitch": float(d_pit[fid]),
                "roll": float(d_rol[fid]),
            })
            cap_ns.append(int(f_cap[fid]))
            if d_delta[fid] is not None:
                deltas_ms.append(d_delta[fid] / 1e6)
            if d_age[fid] is not None:
                ages_ms.append(float(d_age[fid]))
            if f_dup[fid]:
                dup_count += 1
            if f_gap[fid]:
                gap_count += 1
            if f_reg[fid]:
                reg_count += 1
            if pos > 0:
                dt_ns = f_cap[fid] - f_cap[id_list[pos - 1]]
                intervals_ms.append(dt_ns / 1e6)
        segment_slices.append((s_start, len(rows)))

    axis_stats = {
        ax: compute_axis_stats([r[ax] for r in rows], ax, segment_slices, cap_ns)
        for ax in AXES
    }
    combos = compute_combinations(rows, tol=0.05)
    inferred = compute_control_inferred_behaviors(rows, cap_ns, segment_slices)
    resampling = compute_resampling_counts(cap_ns, segment_slices)

    # Intervals distribution
    s_int = sorted(intervals_ms)
    interval_summary = {
        "count": len(s_int),
        "min_ms": round(s_int[0], 4) if s_int else None,
        "p01_ms": round(quantile_sorted(s_int, 0.01), 4) if s_int else None,
        "p05_ms": round(quantile_sorted(s_int, 0.05), 4) if s_int else None,
        "p50_ms": round(quantile_sorted(s_int, 0.50), 4) if s_int else None,
        "mean_ms": round(sum(s_int) / len(s_int), 4) if s_int else None,
        "p95_ms": round(quantile_sorted(s_int, 0.95), 4) if s_int else None,
        "p99_ms": round(quantile_sorted(s_int, 0.99), 4) if s_int else None,
        "max_ms": round(s_int[-1], 4) if s_int else None,
        "lt_8ms": sum(1 for x in s_int if x < 8.0),
        "gt_20ms": sum(1 for x in s_int if x > 20.0),
        "gt_25ms": sum(1 for x in s_int if x > 25.0),
        "gt_100ms": sum(1 for x in s_int if x > 100.0),
        "zero_or_neg": sum(1 for x in s_int if x <= 0.0),
    }

    s_del = sorted(deltas_ms)
    s_age = sorted(ages_ms)
    sync_summary = {
        "delta_ms_min": round(s_del[0], 4) if s_del else None,
        "delta_ms_p50": round(quantile_sorted(s_del, 0.50), 4) if s_del else None,
        "delta_ms_max": round(s_del[-1], 4) if s_del else None,
        "control_age_ms_p50": round(quantile_sorted(s_age, 0.50), 4) if s_age else None,
        "control_age_ms_p95": round(quantile_sorted(s_age, 0.95), 4) if s_age else None,
        "control_age_ms_max": round(s_age[-1], 4) if s_age else None,
    }

    ssim_stats = compute_ffmpeg_consecutive_ssim(paths.video) if run_ssim else None
    pixel_corr = compute_pixel_correlation_sample(paths.video, max_frames=1200) if run_ssim else None

    # Calibration verification against default config
    default_cal = ControllerCalibration().to_metadata_dict()
    cal_matches_default = (meta.get("calibration") == default_cal)

    # Provenance: original capture SHA-256 of session.mp4
    orig_mp4_sha = ((evidence.get("checksums") or {}).get("session.mp4") or {}).get("sha256")
    curr_mp4_sha = ((report.get("integrity") or {}).get("artifacts") or {}).get("session.mp4", {}).get("sha256")

    # Force feedback event timestamps (diagnostic only, NOT collision labels)
    ff_times_s: list[float] = []
    if paths.feedback.exists() and f_cap:
        ft = pq.read_table(paths.feedback, columns=["feedback_timestamp_ns"])
        t0_ns = f_cap[0]
        ff_times_s = [round((ts - t0_ns) / 1e9, 2) for ts in ft["feedback_timestamp_ns"].to_pylist()]

    summary = {
        "session_id": detail.session_id,
        "name": detail.session_id,
        "map_in_metadata": meta.get("map"),
        "game_in_metadata": meta.get("game"),
        "mode_in_metadata": meta.get("mode"),
        "started_at": detail.started_at,
        "is_e03_diagnostic_test": detail.session_id in DIAGNOSTIC_TEST_SESSIONS,
        "duration_s": round(detail.duration_s, 3) if detail.duration_s is not None else None,
        "frames": detail.frames,
        "effective_fps": detail.effective_fps,
        "resolution": detail.resolution,
        "schema_version": detail.schema_version,
        "session_status": detail.session_status,
        "stop_reason": meta.get("stop_reason"),
        "technical_status": detail.technical_status,
        "semantic_review": detail.semantic_review,
        "published_eligible": detail.eligible_for_training,
        "verified_eligible": verified_eligible,
        "verified_eligible_frames": verified_eligible_frames,
        "validation_time_s": validation_time_s,
        "validation_error": validation_error,
        "rejection_reasons": detail.rejection_reasons,
        "has_cuts": edit_manifest is not None,
        "continuous_segments": len(seg_id_lists),
        "segment_frame_counts": [len(s) for s in seg_id_lists],
        "edit_provenance": (
            {
                "original_session_id": edit_manifest["original"]["session_id"],
                "original_frames": edit_manifest["original"]["frames"],
                "kept_frames": edit_manifest["counts"]["frames"],
                "removed_frames": edit_manifest["original"]["frames"] - edit_manifest["counts"]["frames"],
                "reencodes": edit_manifest["reencodes"],
            }
            if edit_manifest
            else None
        ),
        "original_mp4_sha256": orig_mp4_sha,
        "current_mp4_sha256": curr_mp4_sha,
        "calibration_matches_config_default": cal_matches_default,
        "storage_bytes": detail.storage_bytes,
        "storage_mib": round(detail.storage_bytes / (1024**2), 2),
        "duplicate_frames_source_checksum": dup_count,
        "gap_detected_frames": gap_count,
        "timestamp_regression_frames": reg_count,
        "restart_markers_total": (report.get("semantic") or {}).get("restart_markers_total", 0),
        "force_feedback": {
            "status": (report.get("force_feedback") or {}).get("status"),
            "events_count": detail.feedback,
            "event_elapsed_s_diagnostic_only": ff_times_s,
        },
        "frame_intervals": interval_summary,
        "sync_diagnostics": sync_summary,
        "axis_stats": axis_stats,
        "combinations": combos,
        "control_inferred_behaviors": inferred,
        "resampling_estimates": resampling,
        "visual_redundancy_ssim_160x90": ssim_stats,
        "visual_redundancy_pixel_corr": pixel_corr,
    }
    return summary, rows, cap_ns, segment_slices


def aggregate_group(
    group_data: list[tuple[list[dict[str, float]], list[int], list[tuple[int, int]]]]
) -> dict[str, Any]:
    all_rows: list[dict[str, float]] = []
    all_cap: list[int] = []
    all_slices: list[tuple[int, int]] = []
    for rows, cap_ns, slices in group_data:
        offset = len(all_rows)
        all_rows.extend(rows)
        all_cap.extend(cap_ns)
        for s, e in slices:
            all_slices.append((offset + s, offset + e))
    if not all_rows:
        return {"frames": 0}
    total_dur_s = sum(
        (all_cap[e - 1] - all_cap[s]) / 1e9 for s, e in all_slices if e - s > 1
    )
    return {
        "frames": len(all_rows),
        "duration_s": round(total_dur_s, 3),
        "duration_min": round(total_dur_s / 60.0, 3),
        "continuous_segments": len(all_slices),
        "axis_stats": {
            ax: compute_axis_stats([r[ax] for r in all_rows], ax, all_slices, all_cap)
            for ax in AXES
        },
        "combinations": compute_combinations(all_rows, tol=0.05),
        "resampling_estimates": compute_resampling_counts(all_cap, all_slices),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Read-only E05-I1 BC dataset assessment.")
    parser.add_argument("--sessions-root", type=Path, default=REPO_ROOT / "data" / "sessions")
    parser.add_argument("--skip-full-validation", action="store_true", help="Skip full validate_session() check.")
    parser.add_argument("--skip-ssim", action="store_true", help="Skip FFmpeg SSIM / pixel correlation.")
    parser.add_argument("--skip-decode-bench", action="store_true", help="Skip FFmpeg decode speed benchmark.")
    parser.add_argument("--json-out", type=Path, default=None, help="Write full JSON output to file.")
    args = parser.parse_args()

    root = args.sessions_root.resolve()
    details = catalog.discover(root)
    active_ids = {d.session_id for d in details}
    non_session_dirs = sorted(
        p.name for p in root.iterdir() if p.is_dir() and p.name not in active_ids
    )
    trash_dir = root.parent / ".sessions-explorer" / "trash"
    trash_count = len([p for p in trash_dir.iterdir() if p.is_dir()]) if trash_dir.is_dir() else 0

    sessions_out: list[dict[str, Any]] = []
    all_eligible_data: list[tuple[list[dict[str, float]], list[int], list[tuple[int, int]]]] = []
    flight_only_data: list[tuple[list[dict[str, float]], list[int], list[tuple[int, int]]]] = []
    diagnostic_only_data: list[tuple[list[dict[str, float]], list[int], list[tuple[int, int]]]] = []

    categories: dict[str, list[str]] = {
        "eligible": [],
        "tech_approved_pending_semantic": [],
        "tech_rejected": [],
        "interrupted_or_inconsistent": [],
    }

    for d in details:
        print(f"[analyze] Processing {d.session_id} ({d.frames} frames)...", file=sys.stderr)
        s_out, rows, cap_ns, slices = analyze_session(
            root, d, full_validation=not args.skip_full_validation, run_ssim=not args.skip_ssim
        )
        sessions_out.append(s_out)

        is_elig = s_out["verified_eligible"] if s_out["verified_eligible"] is not None else s_out["published_eligible"]
        if d.session_status in ("interrupted", "failed", "recording", "processing", "validating", "unknown"):
            categories["interrupted_or_inconsistent"].append(d.session_id)
        elif is_elig:
            categories["eligible"].append(d.session_id)
            all_eligible_data.append((rows, cap_ns, slices))
            if d.session_id in DIAGNOSTIC_TEST_SESSIONS:
                diagnostic_only_data.append((rows, cap_ns, slices))
            else:
                flight_only_data.append((rows, cap_ns, slices))
        elif d.technical_status == "approved" and d.semantic_review != "approved":
            categories["tech_approved_pending_semantic"].append(d.session_id)
        elif d.technical_status == "rejected":
            categories["tech_rejected"].append(d.session_id)
        else:
            categories["interrupted_or_inconsistent"].append(d.session_id)

    # Check original_mp4_sha256 uniqueness across active sessions
    sha_to_sessions: dict[str, list[str]] = {}
    for s in sessions_out:
        sha = s.get("original_mp4_sha256")
        if sha:
            sha_to_sessions.setdefault(sha, []).append(s["session_id"])
    shared_provenance = {k: v for k, v in sha_to_sessions.items() if len(v) > 1}

    agg_all = aggregate_group(all_eligible_data)
    agg_flight = aggregate_group(flight_only_data)
    agg_diag = aggregate_group(diagnostic_only_data)

    # Decode benchmark on reference edited session (or first eligible)
    decode_bench = None
    if not args.skip_decode_bench and details:
        ref = next((d for d in details if d.session_id == "20261213-162128"), details[0])
        print(f"[analyze] Benchmarking FFmpeg decode on {ref.session_id}...", file=sys.stderr)
        decode_bench = benchmark_video_decoding(root / ref.session_id / "session.mp4", ref.frames)

    frame_counts = {
        "all_eligible_60hz": agg_all.get("frames", 0),
        "all_eligible_30hz": agg_all.get("resampling_estimates", {}).get("30Hz", {}).get("nearest_grid_samples", 0),
        "all_eligible_20hz": agg_all.get("resampling_estimates", {}).get("20Hz", {}).get("nearest_grid_samples", 0),
        "all_eligible_15hz": agg_all.get("resampling_estimates", {}).get("15Hz", {}).get("nearest_grid_samples", 0),
        "all_eligible_10hz": agg_all.get("resampling_estimates", {}).get("10Hz", {}).get("nearest_grid_samples", 0),
        "flight_only_60hz": agg_flight.get("frames", 0),
        "flight_only_30hz": agg_flight.get("resampling_estimates", {}).get("30Hz", {}).get("nearest_grid_samples", 0),
        "flight_only_20hz": agg_flight.get("resampling_estimates", {}).get("20Hz", {}).get("nearest_grid_samples", 0),
        "flight_only_15hz": agg_flight.get("resampling_estimates", {}).get("15Hz", {}).get("nearest_grid_samples", 0),
        "flight_only_10hz": agg_flight.get("resampling_estimates", {}).get("10Hz", {}).get("nearest_grid_samples", 0),
    }

    payload = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "sessions_root": str(root),
        "non_session_auxiliary_dirs": non_session_dirs,
        "trash_sessions_ignored_count": trash_count,
        "categories": categories,
        "shared_provenance_detected": shared_provenance,
        "calibration_contract": ControllerCalibration().to_metadata_dict(),
        "sessions": sessions_out,
        "aggregates": {
            "all_eligible": agg_all,
            "flight_demonstrations_only": agg_flight,
            "e03_diagnostic_tests_only": agg_diag,
        },
        "compute_environment": inspect_compute_environment(),
        "video_decode_benchmark": decode_bench,
        "storage_and_batch_estimates": estimate_storage_and_batches(frame_counts),
    }

    text = json.dumps(payload, indent=2, ensure_ascii=False)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(text + "\n", encoding="utf-8")
        print(f"[analyze] Wrote JSON report to {args.json_out}", file=sys.stderr)
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
