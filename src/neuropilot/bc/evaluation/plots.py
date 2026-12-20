"""Zero-dependency SVG scientific chart generator for Behavioral Cloning evaluation."""

from __future__ import annotations

from html import escape
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from neuropilot.bc.config import TARGET_ORDER, TARGET_RANGES

COLORS = {
    "BC-00A": "#64748b",  # slate
    "BC-00B": "#2563eb",  # blue
    "BC-00C": "#7c3aed",  # violet
    "BC-00D": "#059669",  # emerald
    "BC-01": "#dc2626",   # red
    "BC-01 (seed 42)": "#dc2626",
    "BC-01 (seed 123)": "#ea580c",
    "BC-01 (seed 2026)": "#d97706",
    "BC-01 Full": "#dc2626",
    "BC-01 Ablation": "#0891b2",
    "ground_truth": "#111827",
    "train": "#2563eb",
    "val": "#dc2626",
}

PALETTE = ("#dc2626", "#2563eb", "#059669", "#7c3aed", "#ea580c", "#0891b2", "#64748b", "#d97706")


def _series_color(label: str, idx: int = 0) -> str:
    return COLORS.get(label, PALETTE[idx % len(PALETTE)])


def _svg_header(width: int, height: int, title: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
        f'viewBox="0 0 {width} {height}" style="background:#ffffff;font-family:sans-serif;">',
        f'<text x="{width / 2:.1f}" y="28" text-anchor="middle" font-size="16" '
        f'font-weight="bold" fill="#111827">{escape(title)}</text>',
    ]


def plot_target_distributions(y_true: np.ndarray, out_path: Path, title: str) -> Path:
    """2x2 histogram grid of real command distributions across the 4 axes."""
    w, h = 920, 560
    lines = _svg_header(w, h, title)
    panels = [(0, 60, 55), (1, 490, 55), (2, 60, 310), (3, 490, 310)]
    pw, ph = 390, 200

    for col_idx, x0, y0 in panels:
        axis = TARGET_ORDER[col_idx]
        lo, hi = TARGET_RANGES[axis]
        vals = y_true[:, col_idx]
        counts, edges = np.histogram(vals, bins=20, range=(lo, hi))
        max_c = max(int(counts.max()), 1)

        # Panel border and title
        lines.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>')
        lines.append(
            f'<text x="{x0 + pw / 2:.1f}" y="{y0 - 8}" text-anchor="middle" '
            f'font-size="13" font-weight="bold" fill="#1e293b">{axis} [{lo:.0f}, {hi:.0f}] '
            f'(mean={float(np.mean(vals)):+.3f}, med={float(np.median(vals)):+.3f})</text>'
        )
        bar_w = pw / len(counts)
        for i, c in enumerate(counts):
            bh = (c / max_c) * (ph - 20)
            bx = x0 + i * bar_w
            by = y0 + ph - bh
            lines.append(
                f'<rect x="{bx + 1:.1f}" y="{by:.1f}" width="{max(1.0, bar_w - 2):.1f}" '
                f'height="{bh:.1f}" fill="#3b82f6" opacity="0.85"/>'
            )
        # X-axis labels
        mid = 0.5 * (lo + hi)
        for lbl, frac in ((f"{lo:.1f}", 0.0), (f"{mid:.1f}", 0.5), (f"{hi:.1f}", 1.0)):
            lx = x0 + frac * pw
            lines.append(
                f'<text x="{lx:.1f}" y="{y0 + ph + 16}" text-anchor="middle" '
                f'font-size="11" fill="#475569">{lbl}</text>'
            )
        lines.append(
            f'<text x="{x0 - 6}" y="{y0 + 14}" text-anchor="end" font-size="10" fill="#475569">{max_c}</text>'
        )

    lines.append("</svg>")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path

def plot_metric_comparison(
    metrics_by_baseline: Mapping[str, Mapping[str, Any]],
    *,
    metric_key: str,
    title: str,
    y_label: str,
    out_path: Path,
) -> Path:
    """Grouped bar chart comparing a per-axis metric across baselines."""
    w, h = 880, 440
    lines = _svg_header(w, h, title)
    x0, y0, pw, ph = 80, 65, 760, 290
    lines.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>')

    b_ids = list(metrics_by_baseline.keys())
    all_vals: list[float] = []
    for bid in b_ids:
        for ax in TARGET_ORDER:
            v = metrics_by_baseline[bid]["per_axis"][ax].get(metric_key)
            if v is not None:
                all_vals.append(float(v))
    max_v = max(all_vals) * 1.15 if all_vals else 1.0
    if max_v <= 0:
        max_v = 1.0

    # Horizontal gridlines
    for k in range(5):
        frac = k / 4.0
        gy = y0 + ph - frac * ph
        val = frac * max_v
        lines.append(f'<line x1="{x0}" y1="{gy:.1f}" x2="{x0 + pw}" y2="{gy:.1f}" stroke="#e2e8f0"/>')
        lines.append(
            f'<text x="{x0 - 8}" y="{gy + 4:.1f}" text-anchor="end" font-size="11" fill="#475569">{val:.3f}</text>'
        )

    lines.append(
        f'<text x="20" y="{y0 + ph / 2:.1f}" text-anchor="middle" font-size="12" fill="#334155" '
        f'transform="rotate(-90 20 {y0 + ph / 2:.1f})">{escape(y_label)}</text>'
    )

    group_w = pw / len(TARGET_ORDER)
    bar_w = (group_w * 0.72) / max(len(b_ids), 1)
    for g_idx, ax in enumerate(TARGET_ORDER):
        gx = x0 + g_idx * group_w + group_w * 0.14
        for b_idx, bid in enumerate(b_ids):
            v = metrics_by_baseline[bid]["per_axis"][ax].get(metric_key)
            if v is None:
                continue
            bh = (float(v) / max_v) * ph
            bx = gx + b_idx * bar_w
            by = y0 + ph - bh
            color = _series_color(bid, b_idx)
            lines.append(
                f'<rect x="{bx + 1:.1f}" y="{by:.1f}" width="{max(2.0, bar_w - 2):.1f}" '
                f'height="{bh:.1f}" fill="{color}" opacity="0.9"/>'
            )
            lines.append(
                f'<text x="{bx + bar_w / 2:.1f}" y="{by - 4:.1f}" text-anchor="middle" '
                f'font-size="9" fill="#1e293b">{float(v):.3f}</text>'
            )
        lines.append(
            f'<text x="{x0 + (g_idx + 0.5) * group_w:.1f}" y="{y0 + ph + 20}" text-anchor="middle" '
            f'font-size="13" font-weight="bold" fill="#1e293b">{ax}</text>'
        )

    # Legend
    lx = x0
    ly = y0 + ph + 48
    for idx_b, bid in enumerate(b_ids):
        color = _series_color(bid, idx_b)
        lines.append(f'<rect x="{lx}" y="{ly - 10}" width="14" height="12" fill="{color}"/>')
        lines.append(f'<text x="{lx + 20}" y="{ly}" font-size="11" fill="#1e293b">{escape(bid)}</text>')
        lx += max(115, min(165, int(pw / max(len(b_ids), 1))))

    lines.append("</svg>")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path

def plot_temporal_comparison(
    elapsed_s: np.ndarray,
    y_true: np.ndarray,
    preds_by_baseline: Mapping[str, np.ndarray],
    out_path: Path,
    title: str,
) -> Path:
    """4-row temporal comparison of ground truth vs baseline predictions on validation."""
    w, h = 960, 760
    lines = _svg_header(w, h, title)
    x0, pw, ph = 70, 850, 130
    t_min = float(elapsed_s[0]) if elapsed_s.size else 0.0
    t_max = float(elapsed_s[-1]) if elapsed_s.size else 1.0
    t_span = max(t_max - t_min, 1e-6)

    for col_idx, axis in enumerate(TARGET_ORDER):
        y0 = 55 + col_idx * 165
        lo, hi = TARGET_RANGES[axis]
        span = hi - lo
        lines.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>')
        lines.append(
            f'<text x="{x0 + 8}" y="{y0 + 16}" font-size="12" font-weight="bold" fill="#1e293b">{axis}</text>'
        )
        for lbl, v in ((f"{hi:.1f}", hi), (f"{(lo + hi) / 2:.1f}", (lo + hi) / 2), (f"{lo:.1f}", lo)):
            gy = y0 + ph - ((v - lo) / span) * ph
            lines.append(f'<line x1="{x0}" y1="{gy:.1f}" x2="{x0 + pw}" y2="{gy:.1f}" stroke="#e2e8f0"/>')
            lines.append(
                f'<text x="{x0 - 6}" y="{gy + 4:.1f}" text-anchor="end" font-size="10" fill="#475569">{lbl}</text>'
            )

        def _polyline(series: np.ndarray, color: str, stroke_w: float, opacity: float) -> None:
            pts = []
            for t_val, y_val in zip(elapsed_s, series):
                px = x0 + ((float(t_val) - t_min) / t_span) * pw
                py = y0 + ph - ((float(y_val) - lo) / span) * ph
                pts.append(f"{px:.1f},{py:.1f}")
            lines.append(
                f'<polyline fill="none" stroke="{color}" stroke-width="{stroke_w}" '
                f'opacity="{opacity}" points="{" ".join(pts)}"/>'
            )

        _polyline(y_true[:, col_idx], COLORS["ground_truth"], 1.5, 0.95)
        for idx_b, (bid, arr) in enumerate(preds_by_baseline.items()):
            _polyline(arr[:, col_idx], _series_color(bid, idx_b), 1.2, 0.8)

    # Legend at bottom
    lx, ly = x0, 735
    legend_entries = [("Ground Truth", COLORS["ground_truth"])] + [
        (b, _series_color(b, idx_b)) for idx_b, b in enumerate(preds_by_baseline)
    ]
    for label, color in legend_entries:
        lines.append(f'<line x1="{lx}" y1="{ly - 4}" x2="{lx + 18}" y2="{ly - 4}" stroke="{color}" stroke-width="2.5"/>')
        lines.append(f'<text x="{lx + 24}" y="{ly}" font-size="12" fill="#1e293b">{escape(label)}</text>')
        lx += 135

    lines.append("</svg>")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path

def plot_residual_distributions(
    y_true: np.ndarray,
    preds_by_baseline: Mapping[str, np.ndarray],
    out_path: Path,
    title: str,
) -> Path:
    """2x2 histogram overlay of residuals (y_pred - y_true) per axis."""
    w, h = 920, 580
    lines = _svg_header(w, h, title)
    panels = [(0, 60, 55), (1, 490, 55), (2, 60, 315), (3, 490, 315)]
    pw, ph = 390, 195
    b_ids = list(preds_by_baseline.keys())

    for col_idx, x0, y0 in panels:
        axis = TARGET_ORDER[col_idx]
        lo_r, hi_r = (-1.0, 1.0) if axis == "throttle" else (-1.5, 1.5)
        lines.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>')
        lines.append(
            f'<text x="{x0 + pw / 2:.1f}" y="{y0 - 8}" text-anchor="middle" '
            f'font-size="13" font-weight="bold" fill="#1e293b">Residuos (pred - real): {axis}</text>'
        )
        # Zero vertical line
        zx = x0 + ((0.0 - lo_r) / (hi_r - lo_r)) * pw
        lines.append(f'<line x1="{zx:.1f}" y1="{y0}" x2="{zx:.1f}" y2="{y0 + ph}" stroke="#94a3b8" stroke-dasharray="4,3"/>')

        hists = {}
        max_c = 1
        for bid in b_ids:
            res = preds_by_baseline[bid][:, col_idx] - y_true[:, col_idx]
            counts, edges = np.histogram(res, bins=24, range=(lo_r, hi_r))
            hists[bid] = (counts, edges)
            max_c = max(max_c, int(counts.max()))

        for idx_b, bid in enumerate(b_ids):
            counts, edges = hists[bid]
            pts = []
            for i, c in enumerate(counts):
                mid = 0.5 * (edges[i] + edges[i + 1])
                px = x0 + ((mid - lo_r) / (hi_r - lo_r)) * pw
                py = y0 + ph - (c / max_c) * (ph - 16)
                pts.append(f"{px:.1f},{py:.1f}")
            lines.append(
                f'<polyline fill="none" stroke="{_series_color(bid, idx_b)}" stroke-width="2.0" '
                f'opacity="0.85" points="{" ".join(pts)}"/>'
            )

        for lbl, v in ((f"{lo_r:.1f}", lo_r), ("0.0", 0.0), (f"{hi_r:.1f}", hi_r)):
            lx = x0 + ((v - lo_r) / (hi_r - lo_r)) * pw
            lines.append(
                f'<text x="{lx:.1f}" y="{y0 + ph + 15}" text-anchor="middle" font-size="10" fill="#475569">{lbl}</text>'
            )

    lx, ly = 60, 560
    for idx_b, bid in enumerate(b_ids):
        lines.append(f'<line x1="{lx}" y1="{ly - 4}" x2="{lx + 18}" y2="{ly - 4}" stroke="{_series_color(bid, idx_b)}" stroke-width="2.5"/>')
        lines.append(f'<text x="{lx + 24}" y="{ly}" font-size="12" fill="#1e293b">{escape(bid)}</text>')
        lx += 130

    lines.append("</svg>")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path

def _history_float(row: Mapping[str, Any], key: str) -> float | None:
    v = row.get(key)
    if v is None or v == "":
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if np.isfinite(f) else None


def _detect_history_loss_mode(history: Sequence[Mapping[str, Any]]) -> str:
    """Detect whether training_history represents normalized V5, weighted V4, or conventional V1..V3."""
    if any(_history_float(r, "val_normalized_loss") is not None for r in history):
        return "v5_normalized"
    if any(
        _history_float(r, "train_weighted_loss") is not None
        and _history_float(r, "train_unweighted_loss") is not None
        and abs(float(r["train_weighted_loss"]) - float(r["train_unweighted_loss"])) > 1e-6
        for r in history
    ):
        return "v4_weighted"
    return "conventional"


def _draw_curve_panel(
    lines: list[str],
    *,
    x0: float,
    y0: float,
    pw: float,
    ph: float,
    panel_title: str,
    y_label: str,
    e_min: int,
    e_max: int,
    series: Sequence[tuple[str, str, str, Sequence[tuple[int, float]]]],
    mark_best_epoch: int | None = None,
    mark_best_series_idx: int | None = None,
) -> None:
    """Draw a single self-contained SVG curve panel with strictly comparable series."""
    lines.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>')
    lines.append(
        f'<text x="{x0 + pw / 2:.1f}" y="{y0 - 8}" text-anchor="middle" '
        f'font-size="13" font-weight="bold" fill="#1e293b">{escape(panel_title)}</text>'
    )
    all_y = [v for _, _, _, pts in series for _, v in pts]
    if not all_y:
        lines.append(
            f'<text x="{x0 + pw / 2:.1f}" y="{y0 + ph / 2:.1f}" text-anchor="middle" '
            'font-size="12" fill="#64748b">Indisponivel (sem serie comparavel)</text>'
        )
        return

    e_span = max(e_max - e_min, 1)
    y_max = max(all_y) * 1.12
    if y_max <= 0:
        y_max = 1.0

    for k in range(5):
        frac = k / 4.0
        gy = y0 + ph - frac * ph
        val = frac * y_max
        lines.append(f'<line x1="{x0}" y1="{gy:.1f}" x2="{x0 + pw}" y2="{gy:.1f}" stroke="#e2e8f0"/>')
        lines.append(f'<text x="{x0 - 8}" y="{gy + 4:.1f}" text-anchor="end" font-size="11" fill="#475569">{val:.4f}</text>')

    def _xy(ep: int, val: float) -> tuple[float, float]:
        px = x0 + ((ep - e_min) / e_span) * pw if e_max > e_min else x0 + pw * 0.5
        py = y0 + ph - (val / y_max) * ph
        return px, py

    for idx, (_lbl, col, dash, pts) in enumerate(series):
        if not pts:
            continue
        str_pts = [f"{_xy(ep, v)[0]:.1f},{_xy(ep, v)[1]:.1f}" for ep, v in pts]
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        if len(str_pts) >= 2:
            lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.2"{dash_attr} points="{" ".join(str_pts)}"/>')
        else:
            cx, cy = str_pts[0].split(",")
            lines.append(f'<circle cx="{cx}" cy="{cy}" r="4" fill="{col}"/>')
        if mark_best_epoch is not None and mark_best_series_idx == idx:
            match = [v for ep, v in pts if ep == mark_best_epoch]
            if match:
                bx, by = _xy(mark_best_epoch, match[0])
                lines.append(f'<line x1="{bx:.1f}" y1="{y0}" x2="{bx:.1f}" y2="{y0 + ph}" stroke="#059669" stroke-dasharray="4,3"/>')
                lines.append(f'<circle cx="{bx:.1f}" cy="{by:.1f}" r="4.5" fill="#059669"/>')
                lines.append(
                    f'<text x="{min(bx + 6, x0 + pw - 150):.1f}" y="{max(y0 + 16, by - 8):.1f}" '
                    f'font-size="11" font-weight="bold" fill="#059669">Best ep {mark_best_epoch}: {match[0]:.4f}</text>'
                )

    lines.append(f'<text x="{x0}" y="{y0 + ph + 16}" font-size="11" fill="#475569">Epoch {e_min}</text>')
    lines.append(f'<text x="{x0 + pw}" y="{y0 + ph + 16}" text-anchor="end" font-size="11" fill="#475569">Epoch {e_max}</text>')
    lines.append(
        f'<text x="20" y="{y0 + ph / 2:.1f}" text-anchor="middle" font-size="11" fill="#334155" '
        f'transform="rotate(-90 20 {y0 + ph / 2:.1f})">{escape(y_label)}</text>'
    )

    lx, ly = x0, y0 + ph + 38
    for lbl, col, dash, pts in series:
        if not pts:
            continue
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(f'<line x1="{lx}" y1="{ly - 4}" x2="{lx + 20}" y2="{ly - 4}" stroke="{col}" stroke-width="2.5"{dash_attr}/>')
        lines.append(f'<text x="{lx + 26}" y="{ly}" font-size="11" fill="#1e293b">{escape(lbl)}</text>')
        lx += max(170, len(lbl) * 7 + 44)


def plot_learning_curves(
    history: Sequence[Mapping[str, Any]],
    out_path: Path,
    title: str,
    *,
    loss_mode: str | None = None,
) -> Path:
    """Line chart of strictly scale-consistent training vs validation loss over epochs.

    Revision v2.1: never plots incompatible scales on the same y-axis.
    - Conventional (V1/V2.1/V3): single panel `train_loss` vs `val_loss` (physical unweighted).
    - Weighted (V4): two stacked panels separating unweighted physical loss (comparable + selection)
      and weighted optimization loss (`train_weighted_loss` vs `val_weighted_loss`).
    - Normalized (V5): two stacked panels separating normalized optimization space (`train_loss` vs
      `val_normalized_loss`) and physical selection validation loss (`val_loss`).
    """
    epochs = [int(r["epoch"]) for r in history if r.get("epoch") is not None]
    if not epochs:
        w, h = 880, 430
        lines = _svg_header(w, h, title)
        lines.append('<rect x="80" y="60" width="750" height="290" fill="#f8fafc" stroke="#cbd5e1"/>')
        lines.append(f'<text x="{w / 2:.1f}" y="{h / 2:.1f}" text-anchor="middle" font-size="13" fill="#64748b">No history data</text>')
        lines.append("</svg>")
        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return out_path

    mode = loss_mode or _detect_history_loss_mode(history)
    e_min, e_max = min(epochs), max(epochs)
    va_phys_pairs = [(int(r["epoch"]), float(r["val_loss"])) for r in history if _history_float(r, "val_loss") is not None]
    best_ep = min(va_phys_pairs, key=lambda pair: pair[1])[0] if va_phys_pairs else None

    if mode == "v5_normalized":
        w, h = 900, 680
        lines = _svg_header(w, h, f"{title} [Rev. v2.1 — Escalas Separadas]")
        tr_norm = [(int(r["epoch"]), float(r["train_loss"])) for r in history if _history_float(r, "train_loss") is not None]
        va_norm = [(int(r["epoch"]), float(r["val_normalized_loss"])) for r in history if _history_float(r, "val_normalized_loss") is not None]
        _draw_curve_panel(
            lines,
            x0=82, y0=68, pw=770, ph=235,
            panel_title="Espaco Normalizado Equivalente (Otimizacao V5: throttle em [-1, 1])",
            y_label="SmoothL1 (norm.)",
            e_min=e_min, e_max=e_max,
            series=[
                ("Train Loss (normalizado)", COLORS["train"], "", tr_norm),
                ("Val Normalized Loss", COLORS["val"], "", va_norm),
            ],
            mark_best_epoch=best_ep,
            mark_best_series_idx=1 if va_norm else None,
        )
        _draw_curve_panel(
            lines,
            x0=82, y0=382, pw=770, ph=235,
            panel_title="Espaco Fisico (Selecao Oficial best.pt: val_loss fisica; train fisico indisponivel no historico)",
            y_label="SmoothL1 (fisico)",
            e_min=e_min, e_max=e_max,
            series=[("Val Loss Fisica (selecao best.pt)", "#0f766e", "", va_phys_pairs)],
            mark_best_epoch=best_ep,
            mark_best_series_idx=0 if va_phys_pairs else None,
        )
        lines.append("</svg>")
        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return out_path

    if mode == "v4_weighted":
        w, h = 900, 680
        lines = _svg_header(w, h, f"{title} [Rev. v2.1 — Escalas Separadas]")
        tr_unw = [(int(r["epoch"]), float(r["train_unweighted_loss"])) for r in history if _history_float(r, "train_unweighted_loss") is not None]
        va_unw = [(int(r["epoch"]), float(r.get("val_unweighted_loss") if _history_float(r, "val_unweighted_loss") is not None else r["val_loss"])) for r in history if _history_float(r, "val_loss") is not None]
        tr_w = [(int(r["epoch"]), float(r.get("train_weighted_loss") if _history_float(r, "train_weighted_loss") is not None else r["train_loss"])) for r in history if _history_float(r, "train_loss") is not None]
        va_w = [(int(r["epoch"]), float(r["val_weighted_loss"])) for r in history if _history_float(r, "val_weighted_loss") is not None]
        _draw_curve_panel(
            lines,
            x0=82, y0=68, pw=770, ph=235,
            panel_title="Perda Fisica Nao Ponderada Equivalente (Criterio Oficial de Selecao best.pt)",
            y_label="SmoothL1 (unw.)",
            e_min=e_min, e_max=e_max,
            series=[
                ("Train Unweighted Loss", COLORS["train"], "", tr_unw),
                ("Val Unweighted Loss (best.pt)", COLORS["val"], "", va_unw),
            ],
            mark_best_epoch=best_ep,
            mark_best_series_idx=1 if va_unw else None,
        )
        _draw_curve_panel(
            lines,
            x0=82, y0=382, pw=770, ph=235,
            panel_title="Perda Ponderada Equivalente (Espaco de Otimizacao V4)",
            y_label="SmoothL1 (weighted)",
            e_min=e_min, e_max=e_max,
            series=[
                ("Train Weighted Loss", "#0891b2", "", tr_w),
                ("Val Weighted Loss (diag.)", "#d97706", "", va_w),
            ],
            mark_best_epoch=best_ep,
            mark_best_series_idx=1 if va_w else None,
        )
        lines.append("</svg>")
        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return out_path

    # Conventional unweighted physical SmoothL1 (V1/V2.1/V3 and BC-02..BC-05)
    w, h = 880, 430
    lines = _svg_header(w, h, title)
    tr_pairs = [(int(r["epoch"]), float(r["train_loss"])) for r in history if _history_float(r, "train_loss") is not None]
    _draw_curve_panel(
        lines,
        x0=80, y0=60, pw=750, ph=290,
        panel_title="SmoothL1 Loss (Espaco Fisico Nao Ponderado)",
        y_label="SmoothL1 Loss",
        e_min=e_min, e_max=e_max,
        series=[
            ("Train Loss", COLORS["train"], "", tr_pairs),
            ("Validation Loss", COLORS["val"], "", va_phys_pairs),
        ],
        mark_best_epoch=best_ep,
        mark_best_series_idx=1 if va_phys_pairs else None,
    )
    lines.append("</svg>")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path

def plot_loss_by_axis(
    history: Sequence[Mapping[str, Any]],
    out_path: Path,
    title: str,
    *,
    loss_mode: str | None = None,
) -> Path:
    """2x2 grid of train vs validation SmoothL1 loss curves for each control axis.

    Revision v2.1: in V5 normalized runs, `train_loss_throttle` is in normalized space `[-1, 1]`
    while `val_loss_throttle` is in physical space `[0, 1]`. Rather than overlaying incompatible
    scales for throttle, the throttle panel plots physical `val_loss_throttle` only and explicitly
    labels the normalized training scale incompatibility.
    """
    mode = loss_mode or _detect_history_loss_mode(history)
    w, h = 920, 590
    hdr = f"{title} [Rev. v2.1]" if mode != "conventional" else title
    lines = _svg_header(w, h, hdr)
    panels = [(0, 65, 62), (1, 495, 62), (2, 65, 322), (3, 495, 322)]
    pw, ph = 385, 195
    epochs = [int(r["epoch"]) for r in history if r.get("epoch") is not None]
    e_min = min(epochs) if epochs else 1
    e_max = max(epochs) if epochs else 1
    e_span = max(e_max - e_min, 1)

    for col_idx, x0, y0 in panels:
        axis = TARGET_ORDER[col_idx]
        tr_k = f"train_loss_{axis}"
        va_k = f"val_loss_{axis}"
        tr_pts_raw = [(int(r["epoch"]), float(r[tr_k])) for r in history if _history_float(r, tr_k) is not None]
        va_pts_raw = [(int(r["epoch"]), float(r[va_k])) for r in history if _history_float(r, va_k) is not None]

        # In V5, throttle train_loss is in [-1,1] normalized space while val_loss is in [0,1] physical space.
        incompatible_throttle = (mode == "v5_normalized" and axis == "throttle")
        plotted_series = (
            [(va_pts_raw, COLORS["val"])]
            if incompatible_throttle
            else [(tr_pts_raw, COLORS["train"]), (va_pts_raw, COLORS["val"])]
        )
        vals = [v for pts_raw, _ in plotted_series for _, v in pts_raw]
        y_max = max(vals) * 1.15 if vals else 1.0
        if y_max <= 0:
            y_max = 1.0

        lines.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>')
        panel_hdr = (
            "Loss — throttle (val fisica; train norm. omitido)"
            if incompatible_throttle
            else f"Loss — {axis} (unweighted)"
        )
        lines.append(
            f'<text x="{x0 + pw / 2:.1f}" y="{y0 - 8}" text-anchor="middle" '
            f'font-size="12" font-weight="bold" fill="#1e293b">{escape(panel_hdr)}</text>'
        )
        for frac in (0.0, 0.5, 1.0):
            gy = y0 + ph - frac * ph
            lines.append(f'<line x1="{x0}" y1="{gy:.1f}" x2="{x0 + pw}" y2="{gy:.1f}" stroke="#e2e8f0"/>')
            lines.append(f'<text x="{x0 - 6}" y="{gy + 4:.1f}" text-anchor="end" font-size="10" fill="#475569">{frac * y_max:.3f}</text>')

        for pts_raw, col in plotted_series:
            if not pts_raw:
                continue
            pts = []
            for ep, v in pts_raw:
                px = x0 + ((ep - e_min) / e_span) * pw if e_max > e_min else x0 + pw * 0.5
                py = y0 + ph - (v / y_max) * ph
                pts.append(f"{px:.1f},{py:.1f}")
            if len(pts) >= 2:
                lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="1.8" points="{" ".join(pts)}"/>')
            else:
                cx, cy = pts[0].split(",")
                lines.append(f'<circle cx="{cx}" cy="{cy}" r="3.5" fill="{col}"/>')

        if incompatible_throttle:
            lines.append(
                f'<text x="{x0 + 8}" y="{y0 + 16}" font-size="10" fill="#64748b">'
                "Escalas distintas: train em [-1,1], val em [0,1]</text>"
            )

        lines.append(f'<text x="{x0}" y="{y0 + ph + 14}" font-size="10" fill="#475569">{e_min}</text>')
        lines.append(f'<text x="{x0 + pw}" y="{y0 + ph + 14}" text-anchor="end" font-size="10" fill="#475569">{e_max}</text>')

    lx, ly = 65, 570
    for lbl, col in (("Train (unweighted)", COLORS["train"]), ("Validation (physical unweighted)", COLORS["val"])):
        lines.append(f'<line x1="{lx}" y1="{ly - 4}" x2="{lx + 18}" y2="{ly - 4}" stroke="{col}" stroke-width="2.5"/>')
        lines.append(f'<text x="{lx + 24}" y="{ly}" font-size="12" fill="#1e293b">{lbl}</text>')
        lx += 210

    lines.append("</svg>")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path

def plot_real_vs_pred_axis(
    elapsed_s: np.ndarray,
    y_true_1d: np.ndarray,
    y_pred_1d: np.ndarray,
    *,
    axis: str,
    out_path: Path,
    title: str,
    baseline_pred_1d: np.ndarray | None = None,
    baseline_label: str = "BC-00B Mean",
) -> Path:
    """Dedicated temporal plot of ground truth vs CNN prediction for a single control axis."""
    w, h = 940, 340
    lines = _svg_header(w, h, title)
    x0, y0, pw, ph = 70, 55, 835, 215
    lo, hi = TARGET_RANGES[axis]
    span = hi - lo
    t_min = float(elapsed_s[0]) if elapsed_s.size else 0.0
    t_max = float(elapsed_s[-1]) if elapsed_s.size else 1.0
    t_span = max(t_max - t_min, 1e-6)

    lines.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>')
    for v in (hi, (lo + hi) / 2.0, lo):
        gy = y0 + ph - ((v - lo) / span) * ph
        lines.append(f'<line x1="{x0}" y1="{gy:.1f}" x2="{x0 + pw}" y2="{gy:.1f}" stroke="#e2e8f0"/>')
        lines.append(f'<text x="{x0 - 8}" y="{gy + 4:.1f}" text-anchor="end" font-size="11" fill="#475569">{v:.2f}</text>')

    def _poly(series: np.ndarray, color: str, width_px: float, opacity: float, dash: str = "") -> None:
        pts = []
        for tv, yv in zip(elapsed_s, series):
            px = x0 + ((float(tv) - t_min) / t_span) * pw
            py = y0 + ph - ((float(yv) - lo) / span) * ph
            pts.append(f"{px:.1f},{py:.1f}")
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="{width_px}" '
            f'opacity="{opacity}"{dash_attr} points="{" ".join(pts)}"/>'
        )

    if baseline_pred_1d is not None:
        _poly(baseline_pred_1d, COLORS["BC-00B"], 1.3, 0.7, dash="5,4")
    _poly(y_true_1d, COLORS["ground_truth"], 1.7, 0.92)
    _poly(y_pred_1d, COLORS["BC-01"], 1.5, 0.90)

    lines.append(f'<text x="{x0}" y="{y0 + ph + 18}" font-size="11" fill="#475569">{t_min:.1f}s</text>')
    lines.append(f'<text x="{x0 + pw / 2:.1f}" y="{y0 + ph + 18}" text-anchor="middle" font-size="11" fill="#475569">Tempo na sessao (s)</text>')
    lines.append(f'<text x="{x0 + pw}" y="{y0 + ph + 18}" text-anchor="end" font-size="11" fill="#475569">{t_max:.1f}s</text>')

    lx, ly = x0, y0 + ph + 46
    legend = [("Real (humano)", COLORS["ground_truth"]), ("BC-01 CompactCNN", COLORS["BC-01"])]
    if baseline_pred_1d is not None:
        legend.append((baseline_label, COLORS["BC-00B"]))
    for lbl, col in legend:
        lines.append(f'<line x1="{lx}" y1="{ly - 4}" x2="{lx + 20}" y2="{ly - 4}" stroke="{col}" stroke-width="2.5"/>')
        lines.append(f'<text x="{lx + 26}" y="{ly}" font-size="12" fill="#1e293b">{escape(lbl)}</text>')
        lx += 180

    lines.append("</svg>")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path

def plot_scatter_real_vs_pred(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metrics_per_axis: Mapping[str, Mapping[str, Any]],
    out_path: Path,
    title: str,
) -> Path:
    """2x2 scatter plot of real vs predicted commands with identity diagonal y=x."""
    w, h = 920, 620
    lines = _svg_header(w, h, title)
    panels = [(0, 65, 58), (1, 495, 58), (2, 65, 345), (3, 495, 345)]
    pw, ph = 385, 220

    for col_idx, x0, y0 in panels:
        axis = TARGET_ORDER[col_idx]
        lo, hi = TARGET_RANGES[axis]
        span = hi - lo
        m = metrics_per_axis.get(axis, {})
        r_val = m.get("pearson_r")
        r2_val = m.get("r2")
        r_str = "N/A" if r_val is None else f"{float(r_val):+.3f}"
        r2_str = "N/A" if r2_val is None else f"{float(r2_val):+.3f}"

        lines.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>')
        lines.append(
            f'<text x="{x0 + pw / 2:.1f}" y="{y0 - 8}" text-anchor="middle" '
            f'font-size="13" font-weight="bold" fill="#1e293b">{axis} (r={r_str}, R²={r2_str})</text>'
        )
        # Identity diagonal y_pred = y_true
        lines.append(
            f'<line x1="{x0}" y1="{y0 + ph}" x2="{x0 + pw}" y2="{y0}" stroke="#94a3b8" stroke-dasharray="5,4"/>'
        )
        yt = y_true[:, col_idx]
        yp = y_pred[:, col_idx]
        for tv, pv in zip(yt, yp):
            px = x0 + ((float(tv) - lo) / span) * pw
            py = y0 + ph - ((float(pv) - lo) / span) * ph
            lines.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="2.2" fill="#dc2626" opacity="0.45"/>')

        for lbl, frac in ((f"{lo:.1f}", 0.0), (f"{(lo + hi) / 2:.1f}", 0.5), (f"{hi:.1f}", 1.0)):
            lx = x0 + frac * pw
            lines.append(f'<text x="{lx:.1f}" y="{y0 + ph + 15}" text-anchor="middle" font-size="10" fill="#475569">{lbl}</text>')
            gy = y0 + ph - frac * ph
            lines.append(f'<text x="{x0 - 6}" y="{gy + 4:.1f}" text-anchor="end" font-size="10" fill="#475569">{lbl}</text>')
        lines.append(f'<text x="{x0 + pw / 2:.1f}" y="{y0 + ph + 30}" text-anchor="middle" font-size="10" fill="#334155">Real</text>')

    lines.append("</svg>")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path
