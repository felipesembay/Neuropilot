"""Consolidated multi-architecture scientific comparison for Behavioral Cloning (E05-I5/I6).

Compares CompactCNN V3 (BC-01), ResNet18 (BC-02), MobileNetV3-Small (BC-03),
CompactCNN+GRU (BC-04), CompactCNN+LSTM (BC-05), and recalculated statistical baselines
(BC-00A..D) under two explicitly separated evaluation regimes:
- Regime A: Full validation (each architecture on all its eligible validation samples)
- Regime B: Aligned validation on identical T=8 target frames (same session_id, segment_id,
  frame_id, capture_ns, and ground-truth targets across every single-frame and temporal model)

Never fabricates metrics or plots for architectures that have not been trained yet.
Never treats autocorrelated validation frames as independent statistical observations.
Never auto-labels episodes as semantic flight maneuvers (e.g. obstacle dodge, takeoff, landing).
"""

from __future__ import annotations

import csv
from html import escape
import json
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np
import pyarrow.parquet as pq

from neuropilot.bc.config import TARGET_ORDER, TARGET_RANGES
from neuropilot.bc.dataset import BCDataset
from neuropilot.bc.evaluation.activity_metrics import (
    ACTIVITY_METRICS_VERSION,
    compute_activity_and_natural_piloting_metrics,
)
from neuropilot.bc.evaluation.baselines import (
    MeanBaseline,
    MedianBaseline,
    NeutralBaseline,
    PersistenceBaseline,
)
from neuropilot.bc.evaluation.bc01_eval import (
    COMMON_ALIGNMENT_SEQ_LENGTH,
    _load_history_csv,
    _load_train_targets_for_baselines,
    verify_predictions_parquet_integrity,
)
from neuropilot.bc.evaluation.diagnostics import compute_prediction_diagnostics
from neuropilot.bc.evaluation.event_metrics import (
    EVENT_METRICS_VERSION,
    evaluate_temporal_events,
    extract_axis_episodes,
)
from neuropilot.bc.evaluation.metrics import (
    ACTIVE_THRESHOLD,
    AXIS_CENTERS,
    AXIS_SPANS,
    enforce_split_access,
    evaluate_predictions,
)
from neuropilot.bc.evaluation.plots import plot_metric_comparison
from neuropilot.bc.snapshot import load_and_verify_snapshot

ARCHITECTURE_GROUPS: tuple[dict[str, Any], ...] = (
    {"key": "BC-01", "label": "BC-01 CompactCNN (V3, T=1)", "experiment_id": "BC-01", "regime_filter": "v3_full_train"},
    {"key": "BC-02", "label": "BC-02 ResNet18 (T=1)", "experiment_id": "BC-02", "regime_filter": None},
    {"key": "BC-03", "label": "BC-03 MobileNetV3-Small (T=1)", "experiment_id": "BC-03", "regime_filter": None},
    {"key": "BC-04", "label": "BC-04 CompactCNN+GRU (T=8)", "experiment_id": "BC-04", "regime_filter": None},
    {"key": "BC-05", "label": "BC-05 CompactCNN+LSTM (T=8)", "experiment_id": "BC-05", "regime_filter": None},
)

ARCH_COLORS: dict[str, str] = {
    "BC-00A": "#94a3b8",
    "BC-00B": "#64748b",
    "BC-00C": "#475569",
    "BC-00D": "#0f766e",
    "BC-01": "#dc2626",
    "BC-02": "#2563eb",
    "BC-03": "#7c3aed",
    "BC-04": "#059669",
    "BC-05": "#ea580c",
    "ground_truth": "#111827",
}


def _fmt(v: float | None, digits: int = 4) -> str:
    return "N/A" if v is None else f"{v:.{digits}f}"


def _mean_std(vals: Sequence[float | None]) -> dict[str, float | None]:
    clean = [float(v) for v in vals if v is not None and np.isfinite(v)]
    if not clean:
        return {"mean": None, "std": None, "n": 0}
    arr = np.asarray(clean, dtype=np.float64)
    return {
        "mean": float(np.mean(arr)),
        "std": float(np.std(arr, ddof=1)) if arr.size >= 2 else 0.0,
        "n": int(arr.size),
    }


def _fmt_ms(d: Mapping[str, Any] | None, digits: int = 4) -> str:
    if not d or d.get("mean") is None:
        return "N/A"
    m = float(d["mean"])
    s = d.get("std")
    if s is None or int(d.get("n", 0)) < 2:
        return f"{m:.{digits}f}"
    return f"{m:.{digits}f}±{float(s):.{digits}f}"


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k) for k in fieldnames})


def _load_predictions_parquet(path: Path) -> dict[str, Any]:
    table = pq.read_table(path)
    sids = [str(x) for x in table["session_id"].to_pylist()]
    maps = [str(x) for x in table["map"].to_pylist()]
    segs = [int(x) for x in table["segment_id"].to_pylist()]
    fids = [int(x) for x in table["frame_id"].to_pylist()]
    caps = [int(x) for x in table["capture_ns"].to_pylist()]
    y_true = np.column_stack([
        np.asarray(table["y_true_throttle"].to_pylist(), dtype=np.float64),
        np.asarray(table["y_true_yaw"].to_pylist(), dtype=np.float64),
        np.asarray(table["y_true_pitch"].to_pylist(), dtype=np.float64),
        np.asarray(table["y_true_roll"].to_pylist(), dtype=np.float64),
    ])
    y_pred = np.column_stack([
        np.asarray(table["y_pred_throttle"].to_pylist(), dtype=np.float64),
        np.asarray(table["y_pred_yaw"].to_pylist(), dtype=np.float64),
        np.asarray(table["y_pred_pitch"].to_pylist(), dtype=np.float64),
        np.asarray(table["y_pred_roll"].to_pylist(), dtype=np.float64),
    ])
    keys = [(sids[i], segs[i], fids[i], caps[i]) for i in range(len(sids))]
    return {
        "session_ids": sids,
        "maps": maps,
        "segment_ids": segs,
        "frame_ids": fids,
        "capture_ns": caps,
        "keys": keys,
        "y_true": y_true,
        "y_pred": y_pred,
    }


def _discover_runs_for_group(
    experiments_root: Path,
    models_root: Path,
    *,
    experiment_id: str,
    regime_filter: str | None = None,
) -> list[dict[str, Any]]:
    exp_dir = experiments_root / experiment_id
    mod_dir = models_root / experiment_id
    if not exp_dir.is_dir():
        return []
    skip_dirs = {
        "consolidated",
        "consolidated_v2_1",
        "consolidated_v3",
        "comparison_v1_vs_v2_1",
        "comparison_v1_v2_1_v3",
        "v2_1_dataset_analysis",
        "v3_dataset_analysis",
        "architecture_comparison",
    }
    runs: list[dict[str, Any]] = []
    for cand in sorted(exp_dir.iterdir(), key=lambda p: p.name):
        if not cand.is_dir() or cand.name in skip_dirs:
            continue
        state_p = cand / "run_state.json"
        eval_p = cand / "evaluation.json"
        pred_p = cand / "predictions.parquet"
        if not (state_p.is_file() and eval_p.is_file() and pred_p.is_file()):
            continue
        state = json.loads(state_p.read_text(encoding="utf-8"))
        if state.get("status") != "completed" or not state.get("promotable", False):
            continue
        regime = str(state.get("regime", ""))
        if regime_filter is not None and regime != regime_filter:
            continue

        evaluation = json.loads(eval_p.read_text(encoding="utf-8"))
        run_mod_dir = Path(state["model_dir"]) if state.get("model_dir") else (mod_dir / cand.name)
        model_metrics = (
            json.loads((run_mod_dir / "metrics.json").read_text(encoding="utf-8"))
            if (run_mod_dir / "metrics.json").is_file()
            else {}
        )
        model_config = (
            json.loads((run_mod_dir / "model_config.json").read_text(encoding="utf-8"))
            if (run_mod_dir / "model_config.json").is_file()
            else {}
        )
        runs.append({
            "experiment_id": experiment_id,
            "run_id": cand.name,
            "regime": regime,
            "seed": int(state.get("seed", evaluation.get("seed", 0))),
            "experiment_dir": str(cand),
            "model_dir": str(run_mod_dir),
            "predictions_path": str(pred_p),
            "history_path": str(cand / "training_history.csv"),
            "run_state": state,
            "evaluation": evaluation,
            "model_metrics": model_metrics,
            "model_config": model_config,
        })
    return sorted(runs, key=lambda r: (r["seed"], r["run_id"]))


def _evaluate_run_on_target_keys(
    pred_data: dict[str, Any],
    common_keys: list[tuple[str, int, int, int]],
    ref_y_true: np.ndarray,
    *,
    nominal_dt_ms: float = 50.0,
) -> dict[str, Any]:
    """Slice a run's predictions onto exact `common_keys`, verify target identity, and compute all metrics."""
    key_to_idx = {k: i for i, k in enumerate(pred_data["keys"])}
    missing = [k for k in common_keys if k not in key_to_idx]
    if missing:
        raise ValueError(f"Run predictions missing {len(missing)} common aligned target keys (first: {missing[0]}).")
    idxs = [key_to_idx[k] for k in common_keys]
    yt = pred_data["y_true"][idxs]
    yp = pred_data["y_pred"][idxs]
    if not np.allclose(yt, ref_y_true, atol=1e-5):
        max_diff = float(np.max(np.abs(yt - ref_y_true)))
        raise ValueError(f"Ground-truth target mismatch on common aligned keys (max_abs_diff={max_diff}).")

    sids = [pred_data["session_ids"][i] for i in idxs]
    maps = [pred_data["maps"][i] for i in idxs]
    segs = [pred_data["segment_ids"][i] for i in idxs]
    fids = [pred_data["frame_ids"][i] for i in idxs]
    caps = [pred_data["capture_ns"][i] for i in idxs]

    reg = evaluate_predictions(yt, yp, session_ids=sids, maps=maps)
    diag = compute_prediction_diagnostics(
        yt, yp, session_ids=sids, segment_ids=segs, frame_ids=fids, capture_ns=caps, top_k_errors=10
    )
    act = compute_activity_and_natural_piloting_metrics(
        yt, yp, session_ids=sids, segment_ids=segs, capture_ns=caps, nominal_dt_ms=nominal_dt_ms
    )
    evt = evaluate_temporal_events(
        yt, yp, session_ids=sids, segment_ids=segs, capture_ns=caps, nominal_dt_ms=nominal_dt_ms
    )
    return {
        "n_samples": len(common_keys),
        "regression": reg,
        "diagnostics": diag,
        "activity_metrics": act,
        "event_metrics": evt,
        "y_pred": yp,
    }


def _aggregate_seed_evals(evals: list[dict[str, Any]]) -> dict[str, Any]:
    if not evals:
        return {"n_seeds": 0}
    reg_keys = (
        "mae", "mse", "rmse", "bias", "r2", "pearson_r",
        "active_mae", "active_rmse", "neutral_mae",
        "direction_agreement", "direction_agreement_active", "nmae", "nrmse",
    )
    macro_keys = (
        "macro_mae", "macro_rmse", "macro_active_mae", "macro_active_rmse",
        "macro_neutral_mae", "macro_direction_agreement_active", "macro_nmae", "macro_nrmse",
    )
    diag_keys = (
        "pred_to_true_std_ratio", "active_amplitude_ratio_pred_over_true",
        "pred_neutral_frac", "pred_lag1_autocorr", "step_smoothness_ratio_pred_over_true",
        "rapid_transition_mae",
    )
    act_keys = (
        "true_active_rate", "pred_active_rate", "active_precision", "active_recall",
        "active_f1", "false_activation_rate", "false_negative_rate",
    )
    evt_keys = ("event_precision", "event_recall", "event_f1")

    per_axis: dict[str, Any] = {}
    collapse_count = 0
    total_seed_axes = len(evals) * len(TARGET_ORDER)
    for ax in TARGET_ORDER:
        per_axis[ax] = {
            "regression": {mk: _mean_std([e["regression"]["per_axis"][ax].get(mk) for e in evals]) for mk in reg_keys},
            "diagnostics": {dk: _mean_std([e["diagnostics"]["per_axis"][ax].get(dk) for e in evals]) for dk in diag_keys},
            "activity": {ak: _mean_std([e["activity_metrics"]["per_axis"][ax].get(ak) for e in evals]) for ak in act_keys},
            "direction_both_active": _mean_std(
                [e["activity_metrics"]["per_axis"][ax]["direction_and_intensity"].get("direction_accuracy_on_both_active") for e in evals]
            ),
            "intensity_mae_true_active": _mean_std(
                [e["activity_metrics"]["per_axis"][ax]["direction_and_intensity"].get("intensity_mae_on_true_active") for e in evals]
            ),
            "events": {ek: _mean_std([e["event_metrics"]["per_axis"][ax].get(ek) for e in evals]) for ek in evt_keys},
            "onset_delay_mean_ms": _mean_std(
                [e["event_metrics"]["per_axis"][ax]["onset_delay_ms"].get("mean") for e in evals]
            ),
            "onset_delay_max_abs_ms": _mean_std(
                [e["event_metrics"]["per_axis"][ax]["onset_delay_ms"].get("max_abs_ms") for e in evals]
            ),
            "overlap_event_f1": _mean_std(
                [e["event_metrics"]["per_axis"][ax]["interval_overlap_diagnostic"].get("event_f1") for e in evals]
            ),
            "collapse_seeds": int(sum(1 for e in evals if e["diagnostics"]["per_axis"][ax].get("collapse_flag_low_std"))),
        }
        collapse_count += per_axis[ax]["collapse_seeds"]

    macro = {mk: _mean_std([e["regression"]["macro"].get(mk) for e in evals]) for mk in macro_keys}
    act_macro = {
        k: _mean_std([e["activity_metrics"]["macro"].get(k) for e in evals])
        for k in ("macro_active_f1", "bipolar_axes_active_f1", "pitch_roll_active_f1", "macro_false_activation_rate")
    }
    act_macro["macro_active_f1_n_axes"] = int(evals[0]["activity_metrics"]["macro"].get("macro_active_f1_n_axes", 0))
    act_macro["pitch_roll_active_f1_n_axes"] = int(evals[0]["activity_metrics"]["macro"].get("pitch_roll_active_f1_n_axes", 0))
    evt_macro = {
        k: _mean_std([e["event_metrics"]["macro"].get(k) for e in evals])
        for k in ("macro_event_f1", "bipolar_axes_event_f1", "pitch_roll_event_f1")
    }
    evt_macro["macro_event_f1_n_axes"] = int(evals[0]["event_metrics"]["macro"].get("macro_event_f1_n_axes", 0))
    evt_macro["pitch_roll_event_f1_n_axes"] = int(evals[0]["event_metrics"]["macro"].get("pitch_roll_event_f1_n_axes", 0))
    return {
        "n_seeds": len(evals),
        "seeds": [int(e.get("seed", 0)) for e in evals],
        "collapse_seed_axis_count": collapse_count,
        "collapse_seed_axis_total": total_seed_axes,
        "per_axis": per_axis,
        "macro": macro,
        "activity_macro": act_macro,
        "event_macro": evt_macro,
    }


def _select_reproducible_intervals(
    y_true: np.ndarray,
    mean_preds_by_arch: Mapping[str, np.ndarray],
    *,
    session_ids: Sequence[str],
    segment_ids: Sequence[int],
    capture_ns: Sequence[int],
    window_frames: int = 60,  # 3.0 seconds at 20 Hz
) -> list[dict[str, Any]]:
    """Deterministically select real validation intervals (neutral, active, transition, worst error, pitch/roll)."""
    n = int(y_true.shape[0])
    if n == 0:
        return []
    half = max(5, window_frames // 2)

    def _window_around(center_idx: int) -> tuple[int, int]:
        s = max(0, center_idx - half)
        e = min(n, s + window_frames)
        s = max(0, e - window_frames)
        return s, e

    selected: list[dict[str, Any]] = []

    # 1. Naturally neutral period (lowest bipolar activity density in rolling window)
    bipolar_active = (np.abs(y_true[:, 1:4]) > ACTIVE_THRESHOLD).any(axis=1).astype(np.float64)
    w_len = min(window_frames, n)
    if w_len >= 5:
        csum = np.concatenate([[0.0], np.cumsum(bipolar_active)])
        win_sums = csum[w_len:] - csum[:-w_len]
        best_neut_start = int(np.argmin(win_sums))
        selected.append({
            "slug": "neutral_period",
            "title": "Intervalo Naturalmente Neutro (menor atividade bipolar real)",
            "start": best_neut_start,
            "end": best_neut_start + w_len,
            "selection_rule": "minimum_bipolar_active_count_window",
        })
        best_act_start = int(np.argmax(win_sums))
        selected.append({
            "slug": "active_movement",
            "title": "Intervalo de Movimento Ativo (maior densidade de atividade bipolar real)",
            "start": best_act_start,
            "end": best_act_start + w_len,
            "selection_rule": "maximum_bipolar_active_count_window",
        })

    # 3. Strongest intrasegment command transition
    if n >= 2:
        spans = np.asarray([AXIS_SPANS[a] for a in TARGET_ORDER], dtype=np.float64)
        deltas = np.sum(np.abs(np.diff(y_true, axis=0)) / spans[None, :], axis=1)
        # Zero out cross-segment deltas
        for i in range(len(deltas)):
            if session_ids[i] != session_ids[i + 1] or segment_ids[i] != segment_ids[i + 1]:
                deltas[i] = -1.0
        t_idx = int(np.argmax(deltas)) + 1
        s, e = _window_around(t_idx)
        selected.append({
            "slug": "transition",
            "title": "Intervalo de Transicao Rapida de Comandos",
            "start": s,
            "end": e,
            "selection_rule": "maximum_intrasegment_normalized_command_delta",
        })

    # 4. Highest aggregate prediction error across available architectures
    if mean_preds_by_arch:
        spans = np.asarray([AXIS_SPANS[a] for a in TARGET_ORDER], dtype=np.float64)
        err_stack = [np.mean(np.abs(yp - y_true) / spans[None, :], axis=1) for yp in mean_preds_by_arch.values()]
        mean_err = np.mean(np.vstack(err_stack), axis=0)
        worst_idx = int(np.argmax(mean_err))
        s, e = _window_around(worst_idx)
        selected.append({
            "slug": "worst_error",
            "title": "Intervalo de Maior Erro Medio Entre Arquiteturas",
            "start": s,
            "end": e,
            "selection_rule": "maximum_mean_normalized_abs_error",
        })

    # 5 & 6. Prominent real pitch episode and roll episode (by max intensity, deterministic)
    for col_idx, ax in ((2, "pitch"), (3, "roll")):
        eps = extract_axis_episodes(
            y_true[:, col_idx],
            axis=ax,
            session_ids=session_ids,
            segment_ids=segment_ids,
            capture_ns=capture_ns,
        )
        if eps:
            top_ep = max(eps, key=lambda ep: (ep.max_intensity, ep.duration_frames, -ep.episode_id))
            mid_idx = (top_ep.start_sample_idx + top_ep.end_sample_idx) // 2
            s, e = _window_around(mid_idx)
            selected.append({
                "slug": f"{ax}_episode",
                "title": f"Episodio Real de {ax.capitalize()} (dur={top_ep.duration_ms:.0f}ms, max_int={top_ep.max_intensity:.2f})",
                "start": s,
                "end": e,
                "selection_rule": f"highest_intensity_real_{ax}_episode",
            })

    return selected


def _plot_interval_svg(
    elapsed_s: np.ndarray,
    y_true: np.ndarray,
    preds_by_arch: Mapping[str, np.ndarray],
    *,
    start: int,
    end: int,
    title: str,
    out_path: Path,
) -> Path:
    """Plot 4-axis real vs predicted commands on a selected validation interval (no auto semantic labels)."""
    w, h = 980, 760
    t_sub = elapsed_s[start:end]
    yt_sub = y_true[start:end]
    t_min = float(t_sub[0]) if t_sub.size else 0.0
    t_max = float(t_sub[-1]) if t_sub.size else 1.0
    t_span = max(t_max - t_min, 1e-6)

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        'style="background:#ffffff;font-family:sans-serif;">',
        f'<text x="{w / 2:.1f}" y="28" text-anchor="middle" font-size="15" font-weight="bold" fill="#111827">'
        f"{escape(title)} (t={t_min:.2f}s..{t_max:.2f}s)</text>",
    ]
    x0, pw, ph = 70, 870, 128
    for col_idx, ax in enumerate(TARGET_ORDER):
        y0 = 54 + col_idx * 165
        lo, hi = TARGET_RANGES[ax]
        span = hi - lo
        lines.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>')
        lines.append(f'<text x="{x0 + 8}" y="{y0 + 16}" font-size="12" font-weight="bold" fill="#1e293b">{ax}</text>')
        for lbl, v in ((f"{hi:.1f}", hi), (f"{(lo + hi) / 2:.1f}", (lo + hi) / 2), (f"{lo:.1f}", lo)):
            gy = y0 + ph - ((v - lo) / span) * ph
            lines.append(f'<line x1="{x0}" y1="{gy:.1f}" x2="{x0 + pw}" y2="{gy:.1f}" stroke="#e2e8f0"/>')
            lines.append(f'<text x="{x0 - 6}" y="{gy + 4:.1f}" text-anchor="end" font-size="10" fill="#475569">{lbl}</text>')

        def _poly(series: np.ndarray, col: str, sw: float, op: float) -> None:
            pts = [
                f"{x0 + ((float(tv) - t_min) / t_span) * pw:.1f},{y0 + ph - ((float(yv) - lo) / span) * ph:.1f}"
                for tv, yv in zip(t_sub, series)
            ]
            if len(pts) >= 2:
                lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="{sw}" opacity="{op}" points="{" ".join(pts)}"/>')

        _poly(yt_sub[:, col_idx], ARCH_COLORS["ground_truth"], 2.0, 0.95)
        for ak, arr in preds_by_arch.items():
            _poly(arr[start:end, col_idx], ARCH_COLORS.get(ak, "#2563eb"), 1.5, 0.85)

    lx, ly = x0, 735
    entries = [("Humano (Real)", ARCH_COLORS["ground_truth"])] + [
        (ak, ARCH_COLORS.get(ak, "#2563eb")) for ak in preds_by_arch
    ]
    for lbl, col in entries:
        lines.append(f'<line x1="{lx}" y1="{ly - 4}" x2="{lx + 18}" y2="{ly - 4}" stroke="{col}" stroke-width="2.5"/>')
        lines.append(f'<text x="{lx + 24}" y="{ly}" font-size="12" fill="#1e293b">{escape(lbl)}</text>')
        lx += 135
    lines.append("</svg>")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def _plot_learning_curves_multi_arch(runs_by_arch: Mapping[str, list[dict[str, Any]]], out_path: Path) -> Path:
    w, h = 940, 460
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        'style="background:#ffffff;font-family:sans-serif;">',
        f'<text x="{w / 2:.1f}" y="28" text-anchor="middle" font-size="16" font-weight="bold" fill="#111827">'
        "Curvas de Aprendizado (Val Loss solido / Train Loss tracejado) — Comparacao Entre Arquiteturas</text>",
    ]
    x0, y0, pw, ph = 80, 60, 810, 305
    lines.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>')
    all_series: list[tuple[str, str, list[tuple[int, float]]]] = []
    present_archs: list[str] = []
    for ak, runs in runs_by_arch.items():
        if not runs:
            continue
        col = ARCH_COLORS.get(ak, "#2563eb")
        has_any = False
        for r in runs:
            hist = _load_history_csv(Path(r["history_path"]))
            tr = [(int(row["epoch"]), float(row["train_loss"])) for row in hist if row.get("train_loss") is not None]
            va = [(int(row["epoch"]), float(row["val_loss"])) for row in hist if row.get("val_loss") is not None]
            if tr:
                all_series.append((col, "4,3", tr))
                has_any = True
            if va:
                all_series.append((col, "", va))
                has_any = True
        if has_any:
            present_archs.append(ak)

    if not all_series:
        lines.append(f'<text x="{w / 2:.1f}" y="{h / 2:.1f}" text-anchor="middle" font-size="13" fill="#64748b">Sem historico disponivel</text>')
        lines.append("</svg>")
        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return out_path

    max_ep = max(max(ep for ep, _ in pts) for _, _, pts in all_series)
    max_y = max(max(max(v for _, v in pts) for _, _, pts in all_series) * 1.12, 0.05)
    for k in range(5):
        frac = k / 4.0
        gy = y0 + ph - frac * ph
        lines.append(f'<line x1="{x0}" y1="{gy:.1f}" x2="{x0 + pw}" y2="{gy:.1f}" stroke="#e2e8f0"/>')
        lines.append(f'<text x="{x0 - 8}" y="{gy + 4:.1f}" text-anchor="end" font-size="11" fill="#475569">{frac * max_y:.3f}</text>')
    for col, dash, pts in all_series:
        poly = [
            f"{x0 + ((ep - 1) / max(max_ep - 1, 1)) * pw if max_ep > 1 else x0 + pw * 0.5:.1f},{y0 + ph - (v / max_y) * ph:.1f}"
            for ep, v in pts
        ]
        da = f' stroke-dasharray="{dash}"' if dash else ""
        op = "0.45" if dash else "0.90"
        if len(poly) >= 2:
            lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="1.8" opacity="{op}"{da} points="{" ".join(poly)}"/>')
    lines.append(f'<text x="{x0}" y="{y0 + ph + 18}" font-size="11" fill="#475569">Epoch 1</text>')
    lines.append(f'<text x="{x0 + pw}" y="{y0 + ph + 18}" text-anchor="end" font-size="11" fill="#475569">Epoch {max_ep}</text>')

    lx, ly = x0, y0 + ph + 52
    for ak in present_archs:
        col = ARCH_COLORS.get(ak, "#2563eb")
        lines.append(f'<line x1="{lx}" y1="{ly - 4}" x2="{lx + 20}" y2="{ly - 4}" stroke="{col}" stroke-width="2.5"/>')
        lines.append(f'<text x="{lx + 26}" y="{ly}" font-size="12" fill="#1e293b">{escape(ak)}</text>')
        lx += 130
    lines.append("</svg>")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def _plot_latency_bar_svg(benchmarks_by_arch: Mapping[str, Mapping[str, Any]], out_path: Path) -> Path:
    w, h = 880, 420
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        'style="background:#ffffff;font-family:sans-serif;">',
        f'<text x="{w / 2:.1f}" y="28" text-anchor="middle" font-size="16" font-weight="bold" fill="#111827">'
        "Latencia Isolada P95 (ms, batch_size=1) vs Orcamento de 50 ms (20 Hz)</text>",
    ]
    x0, y0, pw, ph = 85, 62, 745, 275
    lines.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>')
    items: list[tuple[str, float, float]] = []
    for ak, b in benchmarks_by_arch.items():
        gpu_amp = (b.get("inference_pure") or {}).get("gpu_amp_fp16") or {}
        e2e = b.get("end_to_end_preprocess_h2d_gpu_amp_fp16_d2h") or {}
        p95_pure = gpu_amp.get("p95_ms")
        p95_e2e = e2e.get("p95_ms")
        if p95_pure is not None:
            items.append((ak, float(p95_pure), float(p95_e2e) if p95_e2e is not None else float(p95_pure)))
    if not items:
        lines.append(f'<text x="{w / 2:.1f}" y="{h / 2:.1f}" text-anchor="middle" font-size="13" fill="#64748b">Sem benchmarks disponiveis</text>')
        lines.append("</svg>")
        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return out_path

    max_v = max(55.0, max(max(a, b) for _, a, b in items) * 1.15)
    for k in range(5):
        frac = k / 4.0
        gy = y0 + ph - frac * ph
        lines.append(f'<line x1="{x0}" y1="{gy:.1f}" x2="{x0 + pw}" y2="{gy:.1f}" stroke="#e2e8f0"/>')
        lines.append(f'<text x="{x0 - 8}" y="{gy + 4:.1f}" text-anchor="end" font-size="11" fill="#475569">{frac * max_v:.1f} ms</text>')
    # 50 ms reference line
    budget_y = y0 + ph - (50.0 / max_v) * ph
    lines.append(f'<line x1="{x0}" y1="{budget_y:.1f}" x2="{x0 + pw}" y2="{budget_y:.1f}" stroke="#dc2626" stroke-width="1.8" stroke-dasharray="6,4"/>')
    lines.append(f'<text x="{x0 + pw - 6}" y="{budget_y - 5:.1f}" text-anchor="end" font-size="10" fill="#dc2626">Referencia 50 ms (20 Hz)</text>')

    group_w = pw / len(items)
    bar_w = min(46.0, group_w * 0.34)
    for idx, (ak, p95_pure, p95_e2e) in enumerate(items):
        cx = x0 + (idx + 0.5) * group_w
        col = ARCH_COLORS.get(ak, "#2563eb")
        for offset, val, op in ((-bar_w - 2, p95_pure, 0.9), (2, p95_e2e, 0.5)):
            bh = (val / max_v) * ph
            bx = cx + offset
            by = y0 + ph - bh
            lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" height="{bh:.1f}" fill="{col}" opacity="{op}"/>')
            lines.append(f'<text x="{bx + bar_w / 2:.1f}" y="{by - 4:.1f}" text-anchor="middle" font-size="9" fill="#1e293b">{val:.2f}</text>')
        lines.append(f'<text x="{cx:.1f}" y="{y0 + ph + 18}" text-anchor="middle" font-size="12" font-weight="bold" fill="#1e293b">{escape(ak)}</text>')
    lines.append(f'<text x="{x0}" y="{y0 + ph + 46}" font-size="11" fill="#334155">Barra esquerda: GPU AMP FP16 pura (P95) | Barra direita: Ponta-a-ponta isolado Prep+H2D+GPU+D2H (P95)</text>')
    lines.append("</svg>")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def compare_bc_architectures(
    *,
    snapshot_dir: Path,
    sessions_root: Path,
    experiments_root: Path,
    models_root: Path,
    output_dir: Path,
    eval_split: str = "val",
    allow_holdout_eval: bool = False,
    export_md_path: Path | None = None,
) -> dict[str, Any]:
    """Build consolidated cross-architecture comparison across BC-01..BC-05 and BC-00A..D."""
    enforce_split_access(eval_split, allow_holdout_eval=allow_holdout_eval)
    snap_path = Path(snapshot_dir).resolve()
    sess_path = Path(sessions_root).resolve()
    exp_root = Path(experiments_root).resolve()
    mod_root = Path(models_root).resolve()
    out_dir = Path(output_dir).resolve()
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_and_verify_snapshot(snap_path, sessions_root=sess_path, verify_source_eligibility=True)
    target_hz = int(manifest["config"]["sampling"]["target_hz"])
    nominal_dt_ms = 1000.0 / float(target_hz)

    # Exact common T=8 target frames on eval_split
    t8_ds = BCDataset(
        snap_path,
        split=eval_split,
        sequence_length=COMMON_ALIGNMENT_SEQ_LENGTH,
        normalize=False,
        verify_source_eligibility=False,
        manifest=manifest,
    )
    t8_meta = [t8_ds.get_sample_metadata(i) for i in range(len(t8_ds))]
    common_keys = [(m["session_id"], int(m["segment_id"]), int(m["frame_id"]), int(m["capture_ns"])) for m in t8_meta]
    ref_y_true = np.asarray([[m["throttle"], m["yaw"], m["pitch"], m["roll"]] for m in t8_meta], dtype=np.float64)
    t8_sids = [m["session_id"] for m in t8_meta]
    t8_maps = [m["map"] for m in t8_meta]
    t8_segs = [int(m["segment_id"]) for m in t8_meta]
    t8_caps = [int(m["capture_ns"]) for m in t8_meta]

    # Recalculate statistical baselines strictly on V3 train targets and evaluate on exact common T=8 targets
    y_train_v3 = _load_train_targets_for_baselines(snap_path, frozenset())
    b_neutral = NeutralBaseline().fit(y_train_v3)
    b_mean = MeanBaseline().fit(y_train_v3)
    b_median = MedianBaseline().fit(y_train_v3)
    b_pers = PersistenceBaseline()

    # For persistence on common T=8 targets, build from full T=1 val series so even the 1st T=8 frame has its true t-1
    t1_ds = BCDataset(
        snap_path, split=eval_split, sequence_length=1, normalize=False, verify_source_eligibility=False, manifest=manifest
    )
    t1_meta = [t1_ds.get_sample_metadata(i) for i in range(len(t1_ds))]
    t1_keys = [(m["session_id"], int(m["segment_id"]), int(m["frame_id"]), int(m["capture_ns"])) for m in t1_meta]
    t1_y_true = np.asarray([[m["throttle"], m["yaw"], m["pitch"], m["roll"]] for m in t1_meta], dtype=np.float64)
    pers_idx, _, pers_preds_t1 = b_pers.predict_aligned(
        t1_y_true,
        session_ids=[m["session_id"] for m in t1_meta],
        segment_ids=[int(m["segment_id"]) for m in t1_meta],
        capture_ns=[int(m["capture_ns"]) for m in t1_meta],
    )
    pers_by_key = {t1_keys[orig_i]: pred_row for orig_i, pred_row in zip(pers_idx, pers_preds_t1)}

    baselines_aligned: dict[str, Any] = {}
    for bkey, yp_b in (
        ("BC-00A", b_neutral.predict(len(ref_y_true))),
        ("BC-00B", b_mean.predict(len(ref_y_true))),
        ("BC-00C", b_median.predict(len(ref_y_true))),
        ("BC-00D", np.vstack([pers_by_key[k] for k in common_keys])),
    ):
        baselines_aligned[bkey] = {
            "regression": evaluate_predictions(ref_y_true, yp_b, session_ids=t8_sids, maps=t8_maps),
            "activity_metrics": compute_activity_and_natural_piloting_metrics(
                ref_y_true, yp_b, session_ids=t8_sids, segment_ids=t8_segs, capture_ns=t8_caps, nominal_dt_ms=nominal_dt_ms
            ),
            "event_metrics": evaluate_temporal_events(
                ref_y_true, yp_b, session_ids=t8_sids, segment_ids=t8_segs, capture_ns=t8_caps, nominal_dt_ms=nominal_dt_ms
            ),
        }

    runs_by_arch: dict[str, list[dict[str, Any]]] = {}
    full_evals_by_arch: dict[str, list[dict[str, Any]]] = {}
    aligned_evals_by_arch: dict[str, list[dict[str, Any]]] = {}
    agg_full_by_arch: dict[str, Any] = {}
    agg_aligned_by_arch: dict[str, Any] = {}
    agg_seed42_aligned_by_arch: dict[str, Any] = {}
    benchmarks_by_arch: dict[str, Any] = {}
    mean_preds_aligned: dict[str, np.ndarray] = {}

    per_seed_rows: list[dict[str, Any]] = []
    latency_rows: list[dict[str, Any]] = []

    for spec in ARCHITECTURE_GROUPS:
        ak = spec["key"]
        runs = _discover_runs_for_group(
            exp_root, mod_root, experiment_id=spec["experiment_id"], regime_filter=spec["regime_filter"]
        )
        runs_by_arch[ak] = runs

        # Look for an architecture-level benchmark JSON
        for bench_cand in (
            exp_root / spec["experiment_id"] / "inference_benchmark_v3.json",
            exp_root / spec["experiment_id"] / "inference_benchmark.json",
        ):
            if bench_cand.is_file():
                bdata = json.loads(bench_cand.read_text(encoding="utf-8"))
                benchmarks_by_arch[ak] = bdata
                ma = bdata.get("model_architecture", {})
                pure_cpu = (bdata.get("inference_pure") or {}).get("cpu_fp32") or {}
                pure_g32 = (bdata.get("inference_pure") or {}).get("gpu_fp32") or {}
                pure_g16 = (bdata.get("inference_pure") or {}).get("gpu_amp_fp16") or {}
                e2e = bdata.get("end_to_end_preprocess_h2d_gpu_amp_fp16_d2h") or {}
                latency_rows.append({
                    "architecture_key": ak,
                    "architecture": ma.get("architecture"),
                    "sequence_length": bdata.get("sequence_length", 1),
                    "total_params": (ma.get("parameters") or {}).get("total"),
                    "trainable_params": (ma.get("parameters") or {}).get("trainable"),
                    "mmacs_per_sample": ma.get("mmacs_per_sample"),
                    "fp32_weights_mib": ma.get("fp32_weights_mib"),
                    "cpu_fp32_p50_ms": pure_cpu.get("p50_ms"),
                    "cpu_fp32_p95_ms": pure_cpu.get("p95_ms"),
                    "gpu_fp32_p50_ms": pure_g32.get("p50_ms"),
                    "gpu_fp32_p95_ms": pure_g32.get("p95_ms"),
                    "gpu_amp_fp16_p50_ms": pure_g16.get("p50_ms"),
                    "gpu_amp_fp16_p95_ms": pure_g16.get("p95_ms"),
                    "gpu_amp_fp16_p99_ms": pure_g16.get("p99_ms"),
                    "e2e_gpu_amp_p50_ms": e2e.get("p50_ms"),
                    "e2e_gpu_amp_p95_ms": e2e.get("p95_ms"),
                    "vram_alloc_mib": pure_g16.get("peak_vram_allocated_mib"),
                    "vram_reserved_mib": pure_g16.get("peak_vram_reserved_mib"),
                    "ram_rss_mib": bdata.get("host_peak_ram_rss_mib"),
                })
                break

        full_list: list[dict[str, Any]] = []
        aligned_list: list[dict[str, Any]] = []
        pred_arrays_t8: list[np.ndarray] = []

        for r in runs:
            pred_path = Path(r["predictions_path"])
            r["predictions_integrity"] = verify_predictions_parquet_integrity(pred_path, r["evaluation"])
            pdata = _load_predictions_parquet(pred_path)
            # Regime A: Full validation for this run's native population
            full_reg = evaluate_predictions(pdata["y_true"], pdata["y_pred"], session_ids=pdata["session_ids"], maps=pdata["maps"])
            full_diag = compute_prediction_diagnostics(
                pdata["y_true"], pdata["y_pred"],
                session_ids=pdata["session_ids"], segment_ids=pdata["segment_ids"],
                frame_ids=pdata["frame_ids"], capture_ns=pdata["capture_ns"], top_k_errors=10,
            )
            full_act = compute_activity_and_natural_piloting_metrics(
                pdata["y_true"], pdata["y_pred"],
                session_ids=pdata["session_ids"], segment_ids=pdata["segment_ids"],
                capture_ns=pdata["capture_ns"], nominal_dt_ms=nominal_dt_ms,
            )
            full_evt = evaluate_temporal_events(
                pdata["y_true"], pdata["y_pred"],
                session_ids=pdata["session_ids"], segment_ids=pdata["segment_ids"],
                capture_ns=pdata["capture_ns"], nominal_dt_ms=nominal_dt_ms,
            )
            full_list.append({
                "run_id": r["run_id"],
                "seed": r["seed"],
                "n_samples": int(len(pdata["y_true"])),
                "regression": full_reg,
                "diagnostics": full_diag,
                "activity_metrics": full_act,
                "event_metrics": full_evt,
            })

            # Regime B: Common T=8 aligned evaluation
            al = _evaluate_run_on_target_keys(pdata, common_keys, ref_y_true, nominal_dt_ms=nominal_dt_ms)
            al["run_id"] = r["run_id"]
            al["seed"] = r["seed"]
            pred_arrays_t8.append(al.pop("y_pred"))
            aligned_list.append(al)

            for ax in TARGET_ORDER:
                ra = al["regression"]["per_axis"][ax]
                da = al["diagnostics"]["per_axis"][ax]
                aa = al["activity_metrics"]["per_axis"][ax]
                ea = al["event_metrics"]["per_axis"][ax]
                per_seed_rows.append({
                    "architecture_key": ak,
                    "run_id": r["run_id"],
                    "seed": r["seed"],
                    "eval_regime": f"common_t{COMMON_ALIGNMENT_SEQ_LENGTH}_aligned",
                    "n_samples": len(common_keys),
                    "axis": ax,
                    "mae": ra["mae"],
                    "rmse": ra["rmse"],
                    "active_mae": ra["active_mae"],
                    "active_rmse": ra["active_rmse"],
                    "neutral_mae": ra["neutral_mae"],
                    "r2": ra["r2"],
                    "pearson_r": ra["pearson_r"],
                    "std_ratio": da["pred_to_true_std_ratio"],
                    "active_amp_ratio": da["active_amplitude_ratio_pred_over_true"],
                    "collapse_low_std": da["collapse_flag_low_std"],
                    "active_precision": aa["active_precision"],
                    "active_recall": aa["active_recall"],
                    "active_f1": aa["active_f1"],
                    "false_activation_rate": aa["false_activation_rate"],
                    "event_precision": ea["event_precision"],
                    "event_recall": ea["event_recall"],
                    "event_f1": ea["event_f1"],
                    "onset_delay_mean_ms": ea["onset_delay_ms"]["mean"],
                })

        full_evals_by_arch[ak] = full_list
        aligned_evals_by_arch[ak] = aligned_list
        agg_full_by_arch[ak] = _aggregate_seed_evals(full_list)
        agg_aligned_by_arch[ak] = _aggregate_seed_evals(aligned_list)
        s42_only = [e for e in aligned_list if int(e.get("seed", -1)) == 42]
        agg_seed42_aligned_by_arch[ak] = _aggregate_seed_evals(s42_only)
        if pred_arrays_t8:
            mean_preds_aligned[ak] = np.mean(np.stack(pred_arrays_t8, axis=0), axis=0)

    # CSV exports (aligned regime)
    summary_csv_rows: list[dict[str, Any]] = []
    per_axis_csv_rows: list[dict[str, Any]] = []
    activity_csv_rows: list[dict[str, Any]] = []
    event_csv_rows: list[dict[str, Any]] = []

    for spec in ARCHITECTURE_GROUPS:
        ak = spec["key"]
        agg = agg_aligned_by_arch[ak]
        if agg.get("n_seeds", 0) == 0:
            summary_csv_rows.append({"architecture_key": ak, "label": spec["label"], "status": "pending_manual_training", "n_seeds": 0})
            continue
        summary_csv_rows.append({
            "architecture_key": ak,
            "label": spec["label"],
            "status": "evaluated",
            "n_seeds": agg["n_seeds"],
            "aligned_n_samples": len(common_keys),
            "macro_mae_mean": agg["macro"]["macro_mae"]["mean"],
            "macro_rmse_mean": agg["macro"]["macro_rmse"]["mean"],
            "macro_active_mae_mean": agg["macro"]["macro_active_mae"]["mean"],
            "macro_active_rmse_mean": agg["macro"]["macro_active_rmse"]["mean"],
            "macro_neutral_mae_mean": agg["macro"]["macro_neutral_mae"]["mean"],
            "macro_active_f1_mean": agg["activity_macro"]["macro_active_f1"]["mean"],
            "pitch_roll_active_f1_mean": agg["activity_macro"]["pitch_roll_active_f1"]["mean"],
            "macro_event_f1_mean": agg["event_macro"]["macro_event_f1"]["mean"],
            "pitch_roll_event_f1_mean": agg["event_macro"]["pitch_roll_event_f1"]["mean"],
            "collapse_seed_axis_count": agg["collapse_seed_axis_count"],
            "collapse_seed_axis_total": agg["collapse_seed_axis_total"],
        })
        for ax in TARGET_ORDER:
            pa = agg["per_axis"][ax]
            per_axis_csv_rows.append({
                "architecture_key": ak,
                "axis": ax,
                "mae_mean": pa["regression"]["mae"]["mean"],
                "rmse_mean": pa["regression"]["rmse"]["mean"],
                "active_mae_mean": pa["regression"]["active_mae"]["mean"],
                "active_rmse_mean": pa["regression"]["active_rmse"]["mean"],
                "neutral_mae_mean": pa["regression"]["neutral_mae"]["mean"],
                "pearson_r_mean": pa["regression"]["pearson_r"]["mean"],
                "std_ratio_mean": pa["diagnostics"]["pred_to_true_std_ratio"]["mean"],
                "collapse_seeds": pa["collapse_seeds"],
            })
            activity_csv_rows.append({
                "architecture_key": ak,
                "axis": ax,
                "true_active_rate": pa["activity"]["true_active_rate"]["mean"],
                "pred_active_rate": pa["activity"]["pred_active_rate"]["mean"],
                "active_precision": pa["activity"]["active_precision"]["mean"],
                "active_recall": pa["activity"]["active_recall"]["mean"],
                "active_f1": pa["activity"]["active_f1"]["mean"],
                "false_activation_rate": pa["activity"]["false_activation_rate"]["mean"],
                "false_negative_rate": pa["activity"]["false_negative_rate"]["mean"],
                "dir_acc_both_active": pa["direction_both_active"]["mean"],
                "intensity_mae_true_active": pa["intensity_mae_true_active"]["mean"],
            })
            event_csv_rows.append({
                "architecture_key": ak,
                "axis": ax,
                "event_precision": pa["events"]["event_precision"]["mean"],
                "event_recall": pa["events"]["event_recall"]["mean"],
                "event_f1": pa["events"]["event_f1"]["mean"],
                "onset_delay_mean_ms": pa["onset_delay_mean_ms"]["mean"],
            })

    _write_csv(
        out_dir / "architecture_summary_aligned.csv",
        [
            "architecture_key", "label", "status", "n_seeds", "aligned_n_samples",
            "macro_mae_mean", "macro_rmse_mean", "macro_active_mae_mean", "macro_active_rmse_mean",
            "macro_neutral_mae_mean", "macro_active_f1_mean", "pitch_roll_active_f1_mean",
            "macro_event_f1_mean", "pitch_roll_event_f1_mean",
            "collapse_seed_axis_count", "collapse_seed_axis_total",
        ],
        summary_csv_rows,
    )
    _write_csv(
        out_dir / "per_axis_aligned.csv",
        ["architecture_key", "axis", "mae_mean", "rmse_mean", "active_mae_mean", "active_rmse_mean", "neutral_mae_mean", "pearson_r_mean", "std_ratio_mean", "collapse_seeds"],
        per_axis_csv_rows,
    )
    _write_csv(
        out_dir / "per_seed_collapse_and_metrics.csv",
        [
            "architecture_key", "run_id", "seed", "eval_regime", "n_samples", "axis",
            "mae", "rmse", "active_mae", "active_rmse", "neutral_mae", "r2", "pearson_r",
            "std_ratio", "active_amp_ratio", "collapse_low_std",
            "active_precision", "active_recall", "active_f1", "false_activation_rate",
            "event_precision", "event_recall", "event_f1", "onset_delay_mean_ms",
        ],
        per_seed_rows,
    )
    _write_csv(
        out_dir / "activity_metrics_aligned.csv",
        [
            "architecture_key", "axis", "true_active_rate", "pred_active_rate",
            "active_precision", "active_recall", "active_f1",
            "false_activation_rate", "false_negative_rate", "dir_acc_both_active", "intensity_mae_true_active",
        ],
        activity_csv_rows,
    )
    _write_csv(
        out_dir / "event_metrics_aligned.csv",
        ["architecture_key", "axis", "event_precision", "event_recall", "event_f1", "onset_delay_mean_ms"],
        event_csv_rows,
    )
    _write_csv(
        out_dir / "latency_and_resources.csv",
        [
            "architecture_key", "architecture", "sequence_length", "total_params", "trainable_params",
            "mmacs_per_sample", "fp32_weights_mib", "cpu_fp32_p50_ms", "cpu_fp32_p95_ms",
            "gpu_fp32_p50_ms", "gpu_fp32_p95_ms", "gpu_amp_fp16_p50_ms", "gpu_amp_fp16_p95_ms",
            "gpu_amp_fp16_p99_ms", "e2e_gpu_amp_p50_ms", "e2e_gpu_amp_p95_ms",
            "vram_alloc_mib", "vram_reserved_mib", "ram_rss_mib",
        ],
        latency_rows,
    )

    # Generate SVG charts ONLY for actually available trained architectures (never fabricated)
    generated_plots: list[str] = []
    available_archs = [s["key"] for s in ARCHITECTURE_GROUPS if agg_aligned_by_arch[s["key"]].get("n_seeds", 0) > 0]
    if available_archs:
        reg_plot_map: dict[str, Any] = {"BC-00B": baselines_aligned["BC-00B"]["regression"]}
        for ak in available_archs:
            reg_plot_map[ak] = {
                "per_axis": {
                    ax: {
                        mk: agg_aligned_by_arch[ak]["per_axis"][ax]["regression"][mk]["mean"]
                        for mk in ("mae", "rmse", "active_mae")
                    }
                    for ax in TARGET_ORDER
                }
            }
        for mk, lbl, fn in (
            ("mae", "MAE", "arch_comparison_mae.svg"),
            ("rmse", "RMSE", "arch_comparison_rmse.svg"),
            ("active_mae", "Active-MAE", "arch_comparison_active_mae.svg"),
        ):
            p = plot_metric_comparison(
                reg_plot_map,
                metric_key=mk,
                title=f"Comparacao Entre Arquiteturas (Alinhado T=8, N={len(common_keys)}) — {lbl}",
                y_label=lbl,
                out_path=plots_dir / fn,
            )
            generated_plots.append(p.name)

        diag_plot_map = {
            ak: {
                "per_axis": {
                    ax: {
                        "std_ratio": agg_aligned_by_arch[ak]["per_axis"][ax]["diagnostics"]["pred_to_true_std_ratio"]["mean"],
                        "active_f1": agg_aligned_by_arch[ak]["per_axis"][ax]["activity"]["active_f1"]["mean"],
                        "event_f1": agg_aligned_by_arch[ak]["per_axis"][ax]["events"]["event_f1"]["mean"],
                    }
                    for ax in TARGET_ORDER
                }
            }
            for ak in available_archs
        }
        for mk, lbl, fn in (
            ("std_ratio", "Std Ratio (pred/real)", "arch_comparison_std_ratio.svg"),
            ("active_f1", "Active F1", "arch_comparison_active_f1.svg"),
            ("event_f1", "Event F1 (±150ms)", "arch_comparison_event_f1.svg"),
        ):
            p = plot_metric_comparison(
                diag_plot_map,
                metric_key=mk,
                title=f"Comparacao Entre Arquiteturas (Alinhado T=8, N={len(common_keys)}) — {lbl}",
                y_label=lbl,
                out_path=plots_dir / fn,
            )
            generated_plots.append(p.name)

        p = _plot_learning_curves_multi_arch(runs_by_arch, plots_dir / "arch_comparison_learning_curves.svg")
        generated_plots.append(p.name)

        # Reproducible real-vs-predicted command interval plots
        elapsed_s = (np.asarray(t8_caps, dtype=np.float64) - float(t8_caps[0])) / 1e9 if t8_caps else np.array([])
        intervals = _select_reproducible_intervals(
            ref_y_true,
            mean_preds_aligned,
            session_ids=t8_sids,
            segment_ids=t8_segs,
            capture_ns=t8_caps,
        )
        for iv in intervals:
            p = _plot_interval_svg(
                elapsed_s,
                ref_y_true,
                mean_preds_aligned,
                start=iv["start"],
                end=iv["end"],
                title=iv["title"],
                out_path=plots_dir / f"interval_{iv['slug']}.svg",
            )
            generated_plots.append(p.name)

    if benchmarks_by_arch:
        p = _plot_latency_bar_svg(benchmarks_by_arch, plots_dir / "arch_comparison_latency_vram.svg")
        generated_plots.append(p.name)

    payload: dict[str, Any] = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "metrics_version": {
            "activity_metrics": ACTIVITY_METRICS_VERSION,
            "event_metrics": EVENT_METRICS_VERSION,
        },
        "snapshot_id": manifest["snapshot_id"],
        "snapshot_manifest_digest": manifest["manifest_digest"],
        "eval_split": eval_split,
        "holdout_splits_locked": ["test", "ood"],
        "common_alignment_sequence_length": COMMON_ALIGNMENT_SEQ_LENGTH,
        "common_aligned_n_samples": len(common_keys),
        "available_architectures": available_archs,
        "pending_architectures": [s["key"] for s in ARCHITECTURE_GROUPS if s["key"] not in available_archs],
        "baselines_aligned": baselines_aligned,
        "full_validation_by_architecture": agg_full_by_arch,
        "aligned_validation_by_architecture": agg_aligned_by_arch,
        "seed42_aligned_by_architecture": agg_seed42_aligned_by_arch,
        "per_seed_rows": per_seed_rows,
        "benchmarks_by_architecture": benchmarks_by_arch,
        "plots": generated_plots,
    }

    md = _render_comparison_report_md(payload)
    (out_dir / "architecture_comparison.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out_dir / "architecture_comparison_report.md").write_text(md, encoding="utf-8")
    (out_dir / "architecture_comparison_report.txt").write_text(md, encoding="utf-8")
    if export_md_path is not None:
        ep = Path(export_md_path).resolve()
        ep.parent.mkdir(parents=True, exist_ok=True)
        ep.write_text(md, encoding="utf-8")
    return payload


def _render_comparison_report_md(payload: dict[str, Any]) -> str:
    n_al = payload["common_aligned_n_samples"]
    mver = payload.get("metrics_version", {})
    lines = [
        "# NeuroPilot — E05-I5/I6 | Comparação Consolidada de Arquiteturas (Métricas v2.0 Auditadas)",
        "",
        f"- **Gerado em (UTC):** `{payload['generated_at_utc']}`",
        f"- **Versão das Métricas:** `activity_metrics={mver.get('activity_metrics', '2.0')}`, `event_metrics={mver.get('event_metrics', '2.0')}`",
        f"- **Snapshot V3:** `{payload['snapshot_id']}` (`digest={payload['snapshot_manifest_digest'][:16]}…`)",
        f"- **Split de Avaliação:** `{payload['eval_split']}` (Holdouts `test` e `ood` permanecem bloqueados)",
        f"- **Regime B (Validação Alinhada T=8):** `N = {n_al}` targets idênticos para todos os modelos (`BC-00`..`BC-05`)",
        f"- **Arquiteturas disponíveis:** `{payload['available_architectures']}` | **Pendentes de treinamento manual:** `{payload['pending_architectures']}`",
        "",
        "> **Política de Métricas v2.0 (E05-I6.1):**",
        "> 1. **Active F1:** `F1 = 2*TP / (2*TP + FP + FN)`. Quando `TP=0` e `FN>0` (ou `FP>0`), `F1 = 0.0` (nunca `N/A`); `F1` só é indefinido quando `TP=FP=FN=0`. `Precision` permanece indefinida quando `TP+FP=0` sem contaminar `F1` nem remover eixos colapsados do macro.",
        "> 2. **Event F1:** `Event F1 = 2*matched / (2*matched + spurious + missed)`, com a mesma regra de indefinição e associação estritamente 1-para-1 intrassegmento.",
        "> 3. **Action Onset Delay (±150 ms):** associação primária exige `|pred_start - true_start| <= 150 ms` na mesma direção e segmento, garantindo sem clipping artificial que todo par associado respeite `[-150, +150] ms`. A métrica diagnóstica por sobreposição de intervalo (`interval_overlap_diagnostic`) é reportada separadamente.",
        "> 4. **Ressalva metodológica:** Frames a 20 Hz são temporalmente autocorrelacionados e não constituem observações independentes para inferência estatística. Métricas offline não comprovam capacidade de pilotagem autônoma em loop fechado.",
        "",
        "## 1. Comparação Direta — Seed 42 em Todas as Arquiteturas (Validação Alinhada `T=8`, `N = " + str(n_al) + "`)",
        "",
        "| Modelo (Seed 42) | Macro MAE | Macro RMSE | Macro Active-MAE | Macro Neutral-MAE | Macro Active F1 (n_eixos) | Pitch+Roll Act F1 (n) | Macro Event F1 ±150ms (n) | Pitch+Roll Evt F1 (n) | Colapso |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for bkey in ("BC-00A", "BC-00B", "BC-00C", "BC-00D"):
        b = payload["baselines_aligned"][bkey]
        mc = b["regression"]["macro"]
        am = b["activity_metrics"]["macro"]
        em = b["event_metrics"]["macro"]
        lines.append(
            f"| `{bkey}` | {_fmt(mc['macro_mae'])} | {_fmt(mc['macro_rmse'])} | "
            f"{_fmt(mc['macro_active_mae'])} | {_fmt(mc['macro_neutral_mae'])} | "
            f"{_fmt(am['macro_active_f1'], 3)} ({am.get('macro_active_f1_n_axes', 4)}/4) | "
            f"{_fmt(am['pitch_roll_active_f1'], 3)} ({am.get('pitch_roll_active_f1_n_axes', 2)}/2) | "
            f"{_fmt(em['macro_event_f1'], 3)} ({em.get('macro_event_f1_n_axes', 4)}/4) | "
            f"{_fmt(em['pitch_roll_event_f1'], 3)} ({em.get('pitch_roll_event_f1_n_axes', 2)}/2) | — |"
        )
    s42_map = payload.get("seed42_aligned_by_architecture") or {}
    for spec in ARCHITECTURE_GROUPS:
        ak = spec["key"]
        agg = s42_map.get(ak, {})
        if agg.get("n_seeds", 0) == 0:
            lines.append(f"| `{ak}` (s42) | _pendente_ | _pendente_ | _pendente_ | _pendente_ | _pendente_ | _pendente_ | _pendente_ | _pendente_ | — |")
            continue
        am = agg["activity_macro"]
        em = agg["event_macro"]
        lines.append(
            f"| **`{ak}` (s42)** | {_fmt_ms(agg['macro']['macro_mae'])} | "
            f"{_fmt_ms(agg['macro']['macro_rmse'])} | {_fmt_ms(agg['macro']['macro_active_mae'])} | "
            f"{_fmt_ms(agg['macro']['macro_neutral_mae'])} | "
            f"{_fmt_ms(am['macro_active_f1'], 3)} ({am.get('macro_active_f1_n_axes', 4)}/4) | "
            f"{_fmt_ms(am['pitch_roll_active_f1'], 3)} ({am.get('pitch_roll_active_f1_n_axes', 2)}/2) | "
            f"{_fmt_ms(em['macro_event_f1'], 3)} ({em.get('macro_event_f1_n_axes', 4)}/4) | "
            f"{_fmt_ms(em['pitch_roll_event_f1'], 3)} ({em.get('pitch_roll_event_f1_n_axes', 2)}/2) | "
            f"{agg['collapse_seed_axis_count']}/{agg['collapse_seed_axis_total']} |"
        )

    lines.extend([
        "",
        "## 2. Resumo Histórico Consolidado — Todas as Sementes Disponíveis (`BC-01`: 3 seeds; demais: seeds disponíveis, `N = " + str(n_al) + "`)",
        "",
        "| Modelo | Seeds | Macro MAE | Macro RMSE | Macro Active-MAE | Macro Neutral-MAE | Macro Active F1 (n) | Pitch+Roll Act F1 | Macro Event F1 ±150ms (n) | Pitch+Roll Evt F1 | Colapso (seed×eixo) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for spec in ARCHITECTURE_GROUPS:
        ak = spec["key"]
        agg = payload["aligned_validation_by_architecture"][ak]
        if agg.get("n_seeds", 0) == 0:
            lines.append(f"| `{ak}` | 0 | _pendente_ | _pendente_ | _pendente_ | _pendente_ | _pendente_ | _pendente_ | _pendente_ | _pendente_ | — |")
            continue
        am = agg["activity_macro"]
        em = agg["event_macro"]
        lines.append(
            f"| **`{ak}`** | {agg['n_seeds']} | {_fmt_ms(agg['macro']['macro_mae'])} | "
            f"{_fmt_ms(agg['macro']['macro_rmse'])} | {_fmt_ms(agg['macro']['macro_active_mae'])} | "
            f"{_fmt_ms(agg['macro']['macro_neutral_mae'])} | "
            f"{_fmt_ms(am['macro_active_f1'], 3)} ({am.get('macro_active_f1_n_axes', 4)}/4) | "
            f"{_fmt_ms(am['pitch_roll_active_f1'], 3)} | "
            f"{_fmt_ms(em['macro_event_f1'], 3)} ({em.get('macro_event_f1_n_axes', 4)}/4) | "
            f"{_fmt_ms(em['pitch_roll_event_f1'], 3)} | "
            f"{agg['collapse_seed_axis_count']}/{agg['collapse_seed_axis_total']} |"
        )

    lines.extend([
        "",
        "## 3. Comparação por Eixo — Validação Alinhada (`N = " + str(n_al) + "`, Onset ±150 ms)",
        "",
        "| Arquitetura | Eixo | MAE | RMSE | Active-MAE | Neutral-MAE | Pearson r | Std Ratio | Active F1 | FAR (FPR) | Event F1 (±150ms) | Onset Delay Mean (ms) | Onset Max |Δ| (ms) | Overlap Evt F1 (diag.) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for ak in payload["available_architectures"]:
        agg = payload["aligned_validation_by_architecture"][ak]
        for ax in TARGET_ORDER:
            pa = agg["per_axis"][ax]
            lines.append(
                f"| `{ak}` | `{ax}` | {_fmt_ms(pa['regression']['mae'])} | {_fmt_ms(pa['regression']['rmse'])} | "
                f"{_fmt_ms(pa['regression']['active_mae'])} | {_fmt_ms(pa['regression']['neutral_mae'])} | "
                f"{_fmt_ms(pa['regression']['pearson_r'], 3)} | {_fmt_ms(pa['diagnostics']['pred_to_true_std_ratio'], 3)} | "
                f"{_fmt_ms(pa['activity']['active_f1'], 3)} | {_fmt_ms(pa['activity']['false_activation_rate'], 3)} | "
                f"{_fmt_ms(pa['events']['event_f1'], 3)} | {_fmt_ms(pa['onset_delay_mean_ms'], 1)} | "
                f"{_fmt_ms(pa.get('onset_delay_max_abs_ms'), 1)} | {_fmt_ms(pa.get('overlap_event_f1'), 3)} |"
            )

    lines.extend([
        "",
        "## 4. Regime A — Validação Completa Nativa (Sem Misturar Populações)",
        "",
        "| Arquitetura | Seeds | Macro MAE | Macro RMSE | Macro Active-MAE | Colapso |",
        "|---|---:|---:|---:|---:|---:|",
    ])
    for ak in payload["available_architectures"]:
        agg = payload["full_validation_by_architecture"][ak]
        lines.append(
            f"| `{ak}` | {agg['n_seeds']} | {_fmt_ms(agg['macro']['macro_mae'])} | "
            f"{_fmt_ms(agg['macro']['macro_rmse'])} | {_fmt_ms(agg['macro']['macro_active_mae'])} | "
            f"{agg['collapse_seed_axis_count']}/{agg['collapse_seed_axis_total']} |"
        )

    if payload["benchmarks_by_architecture"]:
        lines.extend([
            "",
            "## 5. Benchmark Computacional (`batch_size = 1`, Referência 50 ms @ 20 Hz)",
            "",
            "| Arquitetura | T | Params Total (Trein.) | MMACs | CPU FP32 P95 (ms) | GPU FP32 P95 (ms) | GPU AMP P95 (ms) | E2E AMP P95 (ms) | VRAM Aloc./Res. (MiB) |",
            "|---|---:|---|---:|---:|---:|---:|---:|---:|",
        ])
        for ak, b in payload["benchmarks_by_architecture"].items():
            ma = b.get("model_architecture", {})
            p = ma.get("parameters") or {}
            cpu = (b.get("inference_pure") or {}).get("cpu_fp32") or {}
            g32 = (b.get("inference_pure") or {}).get("gpu_fp32") or {}
            g16 = (b.get("inference_pure") or {}).get("gpu_amp_fp16") or {}
            e2e = b.get("end_to_end_preprocess_h2d_gpu_amp_fp16_d2h") or {}
            vram = f"{_fmt(g16.get('peak_vram_allocated_mib'), 1)} / {_fmt(g16.get('peak_vram_reserved_mib'), 1)}"
            lines.append(
                f"| `{ak}` | {b.get('sequence_length', 1)} | {p.get('total', 0):,} ({p.get('trainable', 0):,}) | "
                f"{_fmt(ma.get('mmacs_per_sample'), 2)} | {_fmt(cpu.get('p95_ms'), 2)} | "
                f"{_fmt(g32.get('p95_ms'), 2)} | {_fmt(g16.get('p95_ms'), 2)} | {_fmt(e2e.get('p95_ms'), 2)} | {vram} |"
            )

    lines.extend([
        "",
        "## 6. Gráficos Gerados (SVG)",
        "",
    ])
    for pname in payload["plots"]:
        lines.append(f"- `plots/{pname}`")
    if not payload["plots"]:
        lines.append("_Nenhum gráfico gerado ainda (execute os treinamentos manuais primeiro)._")

    lines.extend([
        "",
        "## 7. Diretrizes de Interpretação Multicritério",
        "- Não selecionar arquitetura exclusivamente por menor MAE global, menor val_loss, maior Std Ratio, maior frequência de movimentos ou quantidade de parâmetros.",
        "- Um modelo que produz movimentos espúrios em períodos naturalmente neutros (FAR elevado) não deve ser considerado superior apenas por elevar Std Ratio.",
        "- A validação final de pilotagem autônoma só poderá ser estabelecida posteriormente em loop fechado no simulador FPV.",
    ])
    return "\n".join(lines) + "\n"


__all__ = [
    "ARCHITECTURE_GROUPS",
    "compare_bc_architectures",
]
