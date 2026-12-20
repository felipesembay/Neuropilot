"""Controlled V1 vs V2.1 comparison, per-seed collapse diagnostics, and data-collection decision report (E05-I4.1).

Reuses existing evaluation structures and zero-dependency SVG plot primitives.
Never treats consecutive frames as independent observations for statistical inference.
"""

from __future__ import annotations

import csv
from html import escape
import json
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np

from neuropilot.bc.config import TARGET_ORDER
from neuropilot.bc.evaluation.benchmark import format_benchmark_md
from neuropilot.bc.evaluation.consolidate import discover_bc01_runs
from neuropilot.bc.evaluation.plots import plot_metric_comparison

AXIS_METRIC_KEYS = (
    "mae", "mse", "rmse", "bias", "r2", "pearson_r",
    "active_mae", "active_rmse", "neutral_mae",
    "direction_agreement", "direction_agreement_active",
    "nmae", "nrmse",
)
MACRO_METRIC_KEYS = (
    "macro_mae", "macro_rmse", "macro_active_mae", "macro_active_rmse",
    "macro_neutral_mae", "macro_direction_agreement_active",
    "macro_nmae", "macro_nrmse",
)
DIAG_METRIC_KEYS = (
    "pred_to_true_std_ratio",
    "active_amplitude_ratio_pred_over_true",
    "pred_neutral_frac",
    "pred_lag1_autocorr",
    "step_smoothness_ratio_pred_over_true",
    "rapid_transition_mae",
)
# Only strictly positive error/scale metrics allow mathematically meaningful percentage deltas.
PCT_SAFE_KEYS = frozenset({
    "mae", "mse", "rmse", "active_mae", "active_rmse", "neutral_mae",
    "nmae", "nrmse", "macro_mae", "macro_rmse", "macro_active_mae",
    "macro_active_rmse", "macro_neutral_mae", "macro_nmae", "macro_nrmse",
    "pred_to_true_std_ratio", "active_amplitude_ratio_pred_over_true",
    "step_smoothness_ratio_pred_over_true", "rapid_transition_mae",
})


def _fmt(v: float | None, digits: int = 4) -> str:
    return "N/A" if v is None else f"{v:.{digits}f}"


def _mean_std(vals: Sequence[float | None]) -> tuple[float | None, float | None]:
    clean = [float(v) for v in vals if v is not None and np.isfinite(v)]
    if not clean:
        return None, None
    arr = np.asarray(clean, dtype=np.float64)
    return float(np.mean(arr)), (float(np.std(arr, ddof=1)) if arr.size >= 2 else 0.0)


def _delta_dict(v1: float | None, v2: float | None, key: str) -> dict[str, float | None]:
    if v1 is None or v2 is None:
        return {"abs_diff": None, "pct_diff": None}
    abs_d = float(v2 - v1)
    pct_d: float | None = None
    if key in PCT_SAFE_KEYS and abs(v1) > 1e-12:
        pct_d = float((abs_d / abs(v1)) * 100.0)
    return {"abs_diff": abs_d, "pct_diff": pct_d}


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


def _aggregate_group(runs: list[dict[str, Any]]) -> dict[str, Any]:
    per_axis: dict[str, dict[str, dict[str, float | None]]] = {}
    macro: dict[str, dict[str, float | None]] = {}
    diag_axis: dict[str, dict[str, dict[str, float | None]]] = {}
    if not runs:
        return {"n_seeds": 0, "seeds": [], "per_axis": {}, "macro": {}, "diagnostics_per_axis": {}}

    ordered = sorted(runs, key=lambda r: int(r["seed"] or 0))
    for ax in TARGET_ORDER:
        per_axis[ax] = {}
        for mk in AXIS_METRIC_KEYS:
            m, s = _mean_std([r["evaluation"]["full_split"]["BC-01"]["per_axis"][ax].get(mk) for r in ordered])
            per_axis[ax][mk] = {"mean": m, "std": s}
        diag_axis[ax] = {}
        for dk in DIAG_METRIC_KEYS:
            m, s = _mean_std([r["evaluation"]["diagnostics"]["per_axis"][ax].get(dk) for r in ordered])
            diag_axis[ax][dk] = {"mean": m, "std": s}
    for mk in MACRO_METRIC_KEYS:
        m, s = _mean_std([r["evaluation"]["full_split"]["BC-01"]["macro"].get(mk) for r in ordered])
        macro[mk] = {"mean": m, "std": s}

    return {
        "n_seeds": len(ordered),
        "seeds": [r["seed"] for r in ordered],
        "per_axis": per_axis,
        "macro": macro,
        "diagnostics_per_axis": diag_axis,
    }


def _plot_learning_curves_comparison(
    v1_runs: list[dict[str, Any]],
    v2_runs: list[dict[str, Any]],
    out_path: Path,
) -> Path:
    """Compare validation & training loss curves across epochs for V1 vs V2.1 (all seeds)."""
    w, h = 920, 460
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" style="background:#ffffff;font-family:sans-serif;">',
        f'<text x="{w / 2:.1f}" y="28" text-anchor="middle" font-size="16" font-weight="bold" fill="#111827">'
        "Curvas de Aprendizado (Train vs Val SmoothL1) — BC-01 V1 vs V2.1</text>",
    ]
    x0, y0, pw, ph = 80, 62, 790, 305
    lines.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>')

    all_series: list[tuple[str, str, str, list[tuple[int, float]]]] = []
    for tag, group, tr_col, va_col in (
        ("V1", v1_runs, "#93c5fd", "#2563eb"),
        ("V2.1", v2_runs, "#6ee7b7", "#059669"),
    ):
        for r in sorted(group, key=lambda x: int(x["seed"] or 0)):
            hist = _load_history_csv(Path(r["experiment_dir"]) / "training_history.csv")
            tr_pts = [(int(row["epoch"]), float(row["train_loss"])) for row in hist if row.get("train_loss") is not None]
            va_pts = [(int(row["epoch"]), float(row["val_loss"])) for row in hist if row.get("val_loss") is not None]
            if tr_pts:
                all_series.append((f"{tag} s{r['seed']} train", tr_col, "4,3", tr_pts))
            if va_pts:
                all_series.append((f"{tag} s{r['seed']} val", va_col, "", va_pts))

    if not all_series:
        lines.append(f'<text x="{w / 2:.1f}" y="{h / 2:.1f}" text-anchor="middle" font-size="13" fill="#64748b">Sem historico disponivel</text>')
        lines.append("</svg>")
        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return out_path

    max_ep = max(max(ep for ep, _ in pts) for _, _, _, pts in all_series)
    max_y = max(max(v for _, v in pts) for _, _, _, pts in all_series) * 1.12
    max_y = max(max_y, 0.05)

    for k in range(5):
        frac = k / 4.0
        gy = y0 + ph - frac * ph
        lines.append(f'<line x1="{x0}" y1="{gy:.1f}" x2="{x0 + pw}" y2="{gy:.1f}" stroke="#e2e8f0"/>')
        lines.append(f'<text x="{x0 - 8}" y="{gy + 4:.1f}" text-anchor="end" font-size="11" fill="#475569">{frac * max_y:.3f}</text>')

    for _lbl, col, dash, pts in all_series:
        poly = []
        for ep, val in pts:
            px = x0 + ((ep - 1) / max(max_ep - 1, 1)) * pw if max_ep > 1 else x0 + pw * 0.5
            py = y0 + ph - (val / max_y) * ph
            poly.append(f"{px:.1f},{py:.1f}")
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        if len(poly) >= 2:
            lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="1.8" opacity="0.88"{dash_attr} points="{" ".join(poly)}"/>')
        elif poly:
            cx, cy = poly[0].split(",")
            lines.append(f'<circle cx="{cx}" cy="{cy}" r="3.5" fill="{col}"/>')

    lines.append(f'<text x="{x0}" y="{y0 + ph + 18}" font-size="11" fill="#475569">Epoch 1</text>')
    lines.append(f'<text x="{x0 + pw}" y="{y0 + ph + 18}" text-anchor="end" font-size="11" fill="#475569">Epoch {max_ep}</text>')

    lx, ly = x0, y0 + ph + 50
    for lbl, col, dash in (
        ("V1 Val (3 seeds)", "#2563eb", ""),
        ("V1 Train (tracejado)", "#93c5fd", "4,3"),
        ("V2.1 Val (3 seeds)", "#059669", ""),
        ("V2.1 Train (tracejado)", "#6ee7b7", "4,3"),
    ):
        dash_attr = f' stroke-dasharray="{dash}"' if dash else ""
        lines.append(f'<line x1="{lx}" y1="{ly - 4}" x2="{lx + 20}" y2="{ly - 4}" stroke="{col}" stroke-width="2.5"{dash_attr}/>')
        lines.append(f'<text x="{lx + 26}" y="{ly}" font-size="12" fill="#1e293b">{escape(lbl)}</text>')
        lx += 195

    lines.append("</svg>")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def _extract_run_resource_row(r: dict[str, Any]) -> dict[str, Any]:
    mm = r.get("model_metrics") or {}
    rs = r.get("run_state") or {}
    timing = rs.get("timing") or {}
    ov = r["evaluation"]["diagnostics"]["overfitting"]
    train_n = mm.get("train_samples")
    bs = (r.get("training_config") or {}).get("batch_size") or 64
    batches_ep = mm.get("batches_per_epoch") or timing.get("batches_per_epoch") or (
        int((train_n + bs - 1) // bs) if train_n else None
    )
    best_ep = mm.get("best_epoch") or ov.get("best_epoch")
    opt_steps_best = mm.get("optimizer_steps_to_best") or timing.get("optimizer_steps_to_best") or (
        int(best_ep * batches_ep) if (best_ep and batches_ep) else None
    )
    return {
        "run_id": r["run_id"],
        "regime": r["regime"],
        "seed": r["seed"],
        "train_samples": train_n,
        "batches_per_epoch": batches_ep,
        "best_epoch": best_ep,
        "optimizer_steps_to_best": opt_steps_best,
        "epochs_completed": mm.get("epochs_completed"),
        "best_val_loss": mm.get("best_val_loss"),
        "final_train_loss": mm.get("final_train_loss"),
        "final_val_loss": mm.get("final_val_loss"),
        "val_over_train_final": ov.get("val_over_train_at_final_epoch"),
        "total_time_s": mm.get("total_time_s"),
        "peak_ram_rss_mib": mm.get("peak_ram_rss_mib") or timing.get("peak_ram_rss_mib"),
        "peak_vram_allocated_mib": mm.get("peak_vram_allocated_mib") or timing.get("peak_vram_allocated_mib"),
        "peak_vram_reserved_mib": mm.get("peak_vram_reserved_mib") or timing.get("peak_vram_reserved_mib"),
        "macro_mae": r["evaluation"]["full_split"]["BC-01"]["macro"]["macro_mae"],
        "macro_rmse": r["evaluation"]["full_split"]["BC-01"]["macro"]["macro_rmse"],
        "macro_active_mae": r["evaluation"]["full_split"]["BC-01"]["macro"]["macro_active_mae"],
        "macro_active_rmse": r["evaluation"]["full_split"]["BC-01"]["macro"]["macro_active_rmse"],
    }


def _extract_per_seed_collapse_rows(runs: list[dict[str, Any]], version_tag: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for r in sorted(runs, key=lambda x: int(x["seed"] or 0)):
        diag = r["evaluation"]["diagnostics"]["per_axis"]
        ev_ax = r["evaluation"]["full_split"]["BC-01"]["per_axis"]
        for ax in TARGET_ORDER:
            d = diag[ax]
            m = ev_ax[ax]
            rows.append({
                "version": version_tag,
                "run_id": r["run_id"],
                "seed": r["seed"],
                "axis": ax,
                "rmse": m.get("rmse"),
                "active_mae": m.get("active_mae"),
                "r2": m.get("r2"),
                "pearson_r": m.get("pearson_r"),
                "std_ratio": d.get("pred_to_true_std_ratio"),
                "active_amp_ratio": d.get("active_amplitude_ratio_pred_over_true"),
                "pred_neutral_pct": (d["pred_neutral_frac"] * 100.0) if d.get("pred_neutral_frac") is not None else None,
                "true_neutral_pct": (d["true_neutral_frac"] * 100.0) if d.get("true_neutral_frac") is not None else None,
                "pred_ac1": d.get("pred_lag1_autocorr"),
                "true_ac1": d.get("true_lag1_autocorr"),
                "smooth_ratio": d.get("step_smoothness_ratio_pred_over_true"),
                "rapid_transition_mae": d.get("rapid_transition_mae"),
                "collapse_flag": bool(d.get("collapse_flag_low_std")),
            })
    return rows


def compare_v1_vs_v2_1(
    *,
    experiments_bc01_dir: Path,
    models_bc01_dir: Path,
    output_dir: Path,
    v1_regime: str = "full_train",
    v2_regime: str = "v2_1_full_train",
    dataset_comparison_json: Path | None = None,
    benchmark_json: Path | None = None,
    export_md_path: Path | None = None,
) -> dict[str, Any]:
    """Build controlled V1 vs V2.1 comparative report, per-seed diagnostics, plots, and collection decision."""
    all_runs = discover_bc01_runs(experiments_bc01_dir, models_bc01_dir)
    valid = [r for r in all_runs if r["status"] == "completed" and r["promotable"] and r["evaluation"] is not None]
    v1_runs = [r for r in valid if r["regime"] == v1_regime]
    v2_runs = [r for r in valid if r["regime"] == v2_regime]

    v1_agg = _aggregate_group(v1_runs)
    v2_agg = _aggregate_group(v2_runs)

    # Deltas V2.1 - V1 (mean across seeds)
    deltas_per_axis: dict[str, dict[str, dict[str, float | None]]] = {}
    deltas_macro: dict[str, dict[str, float | None]] = {}
    deltas_diag_axis: dict[str, dict[str, dict[str, float | None]]] = {}
    if v1_runs and v2_runs:
        for ax in TARGET_ORDER:
            deltas_per_axis[ax] = {
                mk: _delta_dict(v1_agg["per_axis"][ax][mk]["mean"], v2_agg["per_axis"][ax][mk]["mean"], mk)
                for mk in AXIS_METRIC_KEYS
            }
            deltas_diag_axis[ax] = {
                dk: _delta_dict(
                    v1_agg["diagnostics_per_axis"][ax][dk]["mean"],
                    v2_agg["diagnostics_per_axis"][ax][dk]["mean"],
                    dk,
                )
                for dk in DIAG_METRIC_KEYS
            }
        for mk in MACRO_METRIC_KEYS:
            deltas_macro[mk] = _delta_dict(v1_agg["macro"][mk]["mean"], v2_agg["macro"][mk]["mean"], mk)

    # Statistical baselines: historical V1 (N_train=7207) and recalculated V2.1 (N_train=13209)
    baselines_v1 = v1_runs[0]["evaluation"]["full_split"] if v1_runs else None
    baselines_v2 = v2_runs[0]["evaluation"]["full_split"] if v2_runs else None
    persistence_ref = (v2_runs[0] if v2_runs else v1_runs[0])["evaluation"]["aligned_subset"]["BC-00D"] if (v1_runs or v2_runs) else None

    out_dir = Path(output_dir).resolve()
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    generated_plots: list[str] = []

    if v1_runs and v2_runs:
        v1_struct = {"per_axis": {ax: {mk: v1_agg["per_axis"][ax][mk]["mean"] for mk in AXIS_METRIC_KEYS} for ax in TARGET_ORDER}}
        v2_struct = {"per_axis": {ax: {mk: v2_agg["per_axis"][ax][mk]["mean"] for mk in AXIS_METRIC_KEYS} for ax in TARGET_ORDER}}
        comp_map: dict[str, Any] = {}
        if baselines_v1:
            comp_map["BC-00B (V1)"] = baselines_v1["BC-00B"]
        if baselines_v2:
            comp_map["BC-00B (V2.1)"] = baselines_v2["BC-00B"]
        comp_map["BC-01 V1"] = v1_struct
        comp_map["BC-01 V2.1"] = v2_struct

        for mk, lbl, fname in (
            ("mae", "MAE", "v1_vs_v2_1_mae.svg"),
            ("rmse", "RMSE", "v1_vs_v2_1_rmse.svg"),
            ("active_mae", "Active-MAE", "v1_vs_v2_1_active_mae.svg"),
        ):
            p = plot_metric_comparison(
                comp_map,
                metric_key=mk,
                title=f"BC-01 V1 vs V2.1 (Media 3 Sementes) vs Baselines — {lbl} (Val N=602)",
                y_label=lbl,
                out_path=plots_dir / fname,
            )
            generated_plots.append(p.name)

        # Collapse indicator plots (Std Ratio and Active Amplitude Ratio)
        v1_diag_struct = {"per_axis": {ax: {dk: v1_agg["diagnostics_per_axis"][ax][dk]["mean"] for dk in DIAG_METRIC_KEYS} for ax in TARGET_ORDER}}
        v2_diag_struct = {"per_axis": {ax: {dk: v2_agg["diagnostics_per_axis"][ax][dk]["mean"] for dk in DIAG_METRIC_KEYS} for ax in TARGET_ORDER}}
        diag_map = {"BC-01 V1": v1_diag_struct, "BC-01 V2.1": v2_diag_struct}
        for dk, lbl, fname in (
            ("pred_to_true_std_ratio", "Std Ratio (pred/real)", "v1_vs_v2_1_std_ratio.svg"),
            ("active_amplitude_ratio_pred_over_true", "Active Amplitude Ratio", "v1_vs_v2_1_active_amp_ratio.svg"),
        ):
            p = plot_metric_comparison(
                diag_map,
                metric_key=dk,
                title=f"Indicador de Colapso — {lbl}: BC-01 V1 vs V2.1 (Media 3 Sementes)",
                y_label=lbl,
                out_path=plots_dir / fname,
            )
            generated_plots.append(p.name)

        p = _plot_learning_curves_comparison(v1_runs, v2_runs, plots_dir / "v1_vs_v2_1_learning_curves.svg")
        generated_plots.append(p.name)

    ds_comp = None
    if dataset_comparison_json is not None and Path(dataset_comparison_json).is_file():
        ds_comp = json.loads(Path(dataset_comparison_json).read_text(encoding="utf-8"))

    bench = None
    if benchmark_json is not None and Path(benchmark_json).is_file():
        bench = json.loads(Path(benchmark_json).read_text(encoding="utf-8"))

    payload: dict[str, Any] = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "v1_regime": v1_regime,
        "v2_regime": v2_regime,
        "v1_runs_count": len(v1_runs),
        "v2_runs_count": len(v2_runs),
        "v1_aggregation": v1_agg,
        "v2_1_aggregation": v2_agg,
        "deltas_v2_1_minus_v1": {
            "per_axis": deltas_per_axis,
            "macro": deltas_macro,
            "diagnostics_per_axis": deltas_diag_axis,
        },
        "v1_resources_per_seed": [_extract_run_resource_row(r) for r in sorted(v1_runs, key=lambda x: int(x["seed"] or 0))],
        "v2_1_resources_per_seed": [_extract_run_resource_row(r) for r in sorted(v2_runs, key=lambda x: int(x["seed"] or 0))],
        "per_seed_collapse_diagnostics": (
            _extract_per_seed_collapse_rows(v1_runs, "V1") + _extract_per_seed_collapse_rows(v2_runs, "V2.1")
        ),
        "baselines_v1_train": {k: baselines_v1[k] for k in ("BC-00A", "BC-00B", "BC-00C")} if baselines_v1 else None,
        "baselines_v2_1_train": {k: baselines_v2[k] for k in ("BC-00A", "BC-00B", "BC-00C")} if baselines_v2 else None,
        "persistence_aligned_ref": persistence_ref,
        "benchmark": bench,
        "plots": generated_plots,
    }

    md = _render_comparison_md(payload, ds_comp=ds_comp, v2_runs=v2_runs)
    (out_dir / "bc01_v1_vs_v2_1_comparison.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    md_path = out_dir / "bc01_v1_vs_v2_1_comparison.md"
    txt_path = out_dir / "bc01_v1_vs_v2_1_comparison.txt"
    md_path.write_text(md, encoding="utf-8")
    txt_path.write_text(md, encoding="utf-8")
    if export_md_path is not None:
        ep = Path(export_md_path).resolve()
        ep.parent.mkdir(parents=True, exist_ok=True)
        ep.write_text(md, encoding="utf-8")

    payload["report_md_path"] = str(md_path)
    payload["report_txt_path"] = str(txt_path)
    return payload


def _ms(d: Mapping[str, float | None], n_seeds: int, digits: int = 4) -> str:
    m = d.get("mean")
    s = d.get("std")
    if m is None:
        return "N/A"
    return f"{m:.{digits}f}±{s:.{digits}f}" if n_seeds >= 2 and s is not None else f"{m:.{digits}f}"


def _fmt_delta(d: Mapping[str, float | None], digits: int = 4) -> str:
    a = d.get("abs_diff")
    p = d.get("pct_diff")
    if a is None:
        return "N/A"
    if p is None:
        return f"{a:+.{digits}f}"
    return f"{a:+.{digits}f} ({p:+.1f}%)"


def _render_comparison_md(
    payload: Mapping[str, Any],
    *,
    ds_comp: Mapping[str, Any] | None,
    v2_runs: list[dict[str, Any]],
) -> str:
    v1_n = payload["v1_runs_count"]
    v2_n = payload["v2_runs_count"]
    v1_agg = payload["v1_aggregation"]
    v2_agg = payload["v2_1_aggregation"]
    deltas = payload["deltas_v2_1_minus_v1"]

    lines = [
        "# NeuroPilot — BC-01 V1 vs V2.1: Relatório Comparativo Consolidado e Decisão de Coleta (E05-I4.1)",
        "",
        f"- **Gerado em (UTC):** `{payload['generated_at_utc']}`",
        f"- **Execuções válidas:** `BC-01 V1 = {v1_n}` sementes | `BC-01 V2.1 = {v2_n}` sementes",
        "- **Validação histórica:** `i5_c_controlled` (`N = 602` @ 20 Hz; `N = 601` alinhado à persistência). Holdouts `test` e `ood` bloqueados.",
        "- **Nota metodológica sobre confundidores controlados:** além do volume de treino (`7.207 → 13.209` amostras, `+83,3%`), a expansão V2.1 altera o número de atualizações do otimizador por época (`113 → 207` steps/época com `B = 64`) e a normalização RGB calculada exclusivamente no treino V2.1.",
        "- **Nota sobre inferência estatística:** frames consecutivos a 20 Hz são fortemente autocorrelacionados (`AC1 = 0,71–0,92`) e **não** são tratados como observações independentes; diferenças são reportadas como médias ± DP entre sementes e comparações absolutas/percentuais descritivas.",
        "",
        "---",
        "",
        "## 1. Treinamento, Atualizações do Otimizador e Recursos por Semente",
        "",
        "| Versão | Run ID | Seed | Amostras Treino | Batches/Época | Melhor Época | Steps até Best | Épocas | Best Val Loss | Final Train / Val | Tempo (s) | RAM RSS Pico (MiB) | VRAM Pico Aloc. (MiB) | Macro RMSE | Macro Act-MAE |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for ver, rows in (("V1", payload["v1_resources_per_seed"]), ("V2.1", payload["v2_1_resources_per_seed"])):
        for r in rows:
            lines.append(
                f"| `{ver}` | `{r['run_id']}` | {r['seed']} | {r['train_samples'] or 'N/A'} | "
                f"{r['batches_per_epoch'] or 'N/A'} | {r['best_epoch']} | {r['optimizer_steps_to_best'] or 'N/A'} | "
                f"{r['epochs_completed']} | {_fmt(r['best_val_loss'])} | {_fmt(r['final_train_loss'])} / {_fmt(r['final_val_loss'])} | "
                f"{_fmt(r['total_time_s'], 1)} | {_fmt(r['peak_ram_rss_mib'], 1)} | {_fmt(r['peak_vram_allocated_mib'], 1)} | "
                f"{_fmt(r['macro_rmse'])} | {_fmt(r['macro_active_mae'])} |"
            )

    lines.extend([
        "",
        "---",
        "",
        "## 2. Comparação Principal na Validação (`N = 602`): Baselines (`BC-00` V1 & V2.1) vs `BC-01 V1` vs `BC-01 V2.1`",
        "",
        "| Modelo | Eixo | MAE | RMSE | Bias | R² | Pearson r | Active-MAE | Active-RMSE | Neutral-MAE | Dir.Agree(Act) | NMAE | NRMSE |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for tag, bset in (("BC-00 V1", payload["baselines_v1_train"]), ("BC-00 V2.1", payload["baselines_v2_1_train"])):
        if not bset:
            continue
        for b_id in ("BC-00A", "BC-00B", "BC-00C"):
            if tag == "BC-00 V2.1" and b_id == "BC-00A":
                continue  # Neutral reference is identical
            for ax in TARGET_ORDER:
                a = bset[b_id]["per_axis"][ax]
                lines.append(
                    f"| `{b_id}` ({tag.split()[-1]}) | `{ax}` | {_fmt(a['mae'])} | {_fmt(a['rmse'])} | {_fmt(a['bias'])} | "
                    f"{_fmt(a['r2'])} | {_fmt(a['pearson_r'])} | {_fmt(a['active_mae'])} | {_fmt(a['active_rmse'])} | "
                    f"{_fmt(a['neutral_mae'])} | {_fmt(a['direction_agreement_active'])} | {_fmt(a['nmae'])} | {_fmt(a['nrmse'])} |"
                )
            mc = bset[b_id]["macro"]
            lines.append(
                f"| `{b_id}` ({tag.split()[-1]}) | **Macro** | **{_fmt(mc['macro_mae'])}** | **{_fmt(mc['macro_rmse'])}** | — | — | — | "
                f"**{_fmt(mc['macro_active_mae'])}** | **{_fmt(mc['macro_active_rmse'])}** | **{_fmt(mc['macro_neutral_mae'])}** | "
                f"**{_fmt(mc['macro_direction_agreement_active'])}** | **{_fmt(mc['macro_nmae'])}** | **{_fmt(mc['macro_nrmse'])}** |"
            )

    for tag, agg, n_s in (("BC-01 V1", v1_agg, v1_n), ("BC-01 V2.1", v2_agg, v2_n)):
        if n_s == 0:
            continue
        for ax in TARGET_ORDER:
            a = agg["per_axis"][ax]
            lines.append(
                f"| **`{tag}`** | `{ax}` | {_ms(a['mae'], n_s)} | {_ms(a['rmse'], n_s)} | {_ms(a['bias'], n_s)} | "
                f"{_ms(a['r2'], n_s)} | {_ms(a['pearson_r'], n_s)} | {_ms(a['active_mae'], n_s)} | {_ms(a['active_rmse'], n_s)} | "
                f"{_ms(a['neutral_mae'], n_s)} | {_ms(a['direction_agreement_active'], n_s)} | {_ms(a['nmae'], n_s)} | {_ms(a['nrmse'], n_s)} |"
            )
        mc = agg["macro"]
        lines.append(
            f"| **`{tag}`** | **Macro** | **{_ms(mc['macro_mae'], n_s)}** | **{_ms(mc['macro_rmse'], n_s)}** | — | — | — | "
            f"**{_ms(mc['macro_active_mae'], n_s)}** | **{_ms(mc['macro_active_rmse'], n_s)}** | **{_ms(mc['macro_neutral_mae'], n_s)}** | "
            f"**{_ms(mc['macro_direction_agreement_active'], n_s)}** | **{_ms(mc['macro_nmae'], n_s)}** | **{_ms(mc['macro_nrmse'], n_s)}** |"
        )

    if payload["persistence_aligned_ref"]:
        pm = payload["persistence_aligned_ref"]["macro"]
        lines.extend([
            "",
            f"*(Referência diagnóstica `BC-00D` Persistence em `N = 601` alinhado: Macro MAE=`{_fmt(pm['macro_mae'])}`, RMSE=`{_fmt(pm['macro_rmse'])}`, Active-MAE=`{_fmt(pm['macro_active_mae'])}`.)*",
        ])

    lines.extend([
        "",
        "### 2.1 Diferenças Diretas (`V2.1 − V1`, Média das 3 Sementes)",
        "",
        "*(Percentual omitido em Bias, R² e Pearson r por cruzarem zero; sinal negativo em MAE/RMSE/Active-MAE indica melhora; sinal positivo em R²/Pearson/Std Ratio indica melhora.)*",
        "",
    ])
    if v1_n > 0 and v2_n > 0:
        lines.append("| Eixo | Δ MAE | Δ RMSE | Δ Active-MAE | Δ R² | Δ Pearson r | Δ Std Ratio | Δ Active Amp Ratio | Δ Smooth Ratio |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
        for ax in TARGET_ORDER:
            da = deltas["per_axis"][ax]
            dd = deltas["diagnostics_per_axis"][ax]
            lines.append(
                f"| `{ax}` | {_fmt_delta(da['mae'])} | {_fmt_delta(da['rmse'])} | {_fmt_delta(da['active_mae'])} | "
                f"{_fmt_delta(da['r2'])} | {_fmt_delta(da['pearson_r'])} | {_fmt_delta(dd['pred_to_true_std_ratio'], 3)} | "
                f"{_fmt_delta(dd['active_amplitude_ratio_pred_over_true'], 3)} | {_fmt_delta(dd['step_smoothness_ratio_pred_over_true'], 3)} |"
            )
        dm = deltas["macro"]
        lines.append(
            f"| **Macro** | **{_fmt_delta(dm['macro_mae'])}** | **{_fmt_delta(dm['macro_rmse'])}** | **{_fmt_delta(dm['macro_active_mae'])}** | — | — | — | — | — |"
        )
    else:
        lines.append("_Aguardando conclusão das execuções manuais de `BC-01 V2.1` para calcular deltas `V2.1 − V1`._")

    lines.extend([
        "",
        "---",
        "",
        "## 3. Diagnósticos Individuais por Semente (Indicadores de Colapso em TODAS as Sementes)",
        "",
        "| Versão | Seed | Eixo | RMSE | Active-MAE | R² | Pearson r | Std Ratio | Act. Amp Ratio | Pred Neutro% (Real%) | Pred AC1 (Real) | Smooth Ratio | Rapid Trans. MAE | Colapso (<0.25) |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---|---|---:|---:|---|",
    ])
    for row in payload["per_seed_collapse_diagnostics"]:
        pn = f"{row['pred_neutral_pct']:.1f}% ({row['true_neutral_pct']:.1f}%)" if row["pred_neutral_pct"] is not None else "N/A"
        ac = f"{_fmt(row['pred_ac1'], 3)} ({_fmt(row['true_ac1'], 3)})"
        lines.append(
            f"| `{row['version']}` | {row['seed']} | `{row['axis']}` | {_fmt(row['rmse'])} | {_fmt(row['active_mae'])} | "
            f"{_fmt(row['r2'])} | {_fmt(row['pearson_r'])} | {_fmt(row['std_ratio'], 3)} | {_fmt(row['active_amp_ratio'], 3)} | "
            f"{pn} | {ac} | {_fmt(row['smooth_ratio'], 3)} | {_fmt(row['rapid_transition_mae'])} | `{row['collapse_flag']}` |"
        )

    lines.extend([
        "",
        "---",
        "",
        "## 4. Diagnóstico Orientado à Decisão sobre Novas Gravações",
        "",
    ])
    if ds_comp:
        v1t = ds_comp["train_v1"]
        v2t = ds_comp["train_v2_1"]
        low_b1 = v1t["throttle_bands"]["0.00-0.05"]["pct"]
        low_b2 = v2t["throttle_bands"]["0.00-0.05"]["pct"]
        mid_low2 = v2t["throttle_bands"]["0.05-0.25"]["pct"] + v2t["throttle_bands"]["0.25-0.45"]["pct"]
        lines.extend([
            "### 4.1 Evidências do dataset (`V1 → V2.1`)",
            f"- **Cobertura de throttle baixo (`[0.00, 0.05]`):** `{low_b1:.2f}% → {low_b2:.2f}%` (`162 → 428` amostras; `2,64×`), com saturação alta (`[0.95, 1.00]`) caindo de `{v1t['throttle_bands']['0.95-1.00']['pct']:.2f}%` para `{v2t['throttle_bands']['0.95-1.00']['pct']:.2f}%` e taxa de transições de faixa subindo de `{v1t['throttle_band_transitions']['band_change_pct']:.2f}%` para `{v2t['throttle_band_transitions']['band_change_pct']:.2f}%`.",
            f"- **Lacuna persistente em throttle intermediário-baixo `(0.05, 0.45)`:** apenas `{mid_low2:.2f}%` das amostras em V2.1 (`102 / 13.209`).",
            f"- **Representação de atitude ativa (`pitch`/`roll`/`yaw`):** embora a contagem absoluta de frames ativos tenha subido (~`+57%`), a proporção ativa diminuiu (`yaw`: `{v1t['per_axis']['yaw']['active_pct']:.1f}% → {v2t['per_axis']['yaw']['active_pct']:.1f}%`; `pitch`: `{v1t['per_axis']['pitch']['active_pct']:.1f}% → {v2t['per_axis']['pitch']['active_pct']:.1f}%`; `roll`: `{v1t['per_axis']['roll']['active_pct']:.1f}% → {v2t['per_axis']['roll']['active_pct']:.1f}%`), e frames com os 3 bipolares neutros subiram de `{v1t['joint_distribution']['active_bipolar_count_pct']['0']:.1f}%` para `{v2t['joint_distribution']['active_bipolar_count_pct']['0']:.1f}%`.",
            "",
        ])

    if v1_n > 0 and v2_n > 0:
        collapsed_v1 = sum(1 for r in payload["per_seed_collapse_diagnostics"] if r["version"] == "V1" and r["collapse_flag"])
        collapsed_v2 = sum(1 for r in payload["per_seed_collapse_diagnostics"] if r["version"] == "V2.1" and r["collapse_flag"])
        worst_ax = max(TARGET_ORDER, key=lambda ax: v2_agg["per_axis"][ax]["active_mae"]["mean"] or 0.0)
        lines.extend([
            "### 4.2 Impacto observado no modelo (`V1 → V2.1`)",
            f"- **Colapso (`Std Ratio < 0.25`):** `{collapsed_v1}/{v1_n * 4}` pares (seed×eixo) colapsados em V1 → `{collapsed_v2}/{v2_n * 4}` em V2.1.",
            f"- **Eixo com maior Active-MAE médio em V2.1:** `{worst_ax}` (`{_ms(v2_agg['per_axis'][worst_ax]['active_mae'], v2_n)}`).",
            "- **Inspeção visual dos maiores erros:** verificar `experiments/behavioral_cloning/BC-01/<run_id>/plots/worst_val_errors_grid.png` para associar erros máximos às cenas visuais (sem gerar rótulos automáticos).",
            "",
        ])
        if v2_runs:
            top_errs = v2_runs[0]["evaluation"]["diagnostics"].get("top_errors", [])[:5]
            if top_errs:
                lines.append(f"#### Top 5 erros na validação (referência `{v2_runs[0]['run_id']}`)")
                lines.append("")
                lines.append("| Rank | Frame | Tempo (s) | Eixo Dominante | Norm Err | Real (T, Y, P, R) | Prev (T, Y, P, R) |")
                lines.append("|---:|---:|---:|---|---:|---|---|")
                for e in top_errs:
                    yt, yp = e["y_true"], e["y_pred"]
                    lines.append(
                        f"| {e['rank']} | {e['frame_id']} | {e['elapsed_s']:.2f} | `{e['dominant_axis']}` | "
                        f"{e['mean_normalized_abs_error']:.4f} | ({yt['throttle']:.2f}, {yt['yaw']:+.2f}, {yt['pitch']:+.2f}, {yt['roll']:+.2f}) | "
                        f"({yp['throttle']:.2f}, {yp['yaw']:+.2f}, {yp['pitch']:+.2f}, {yp['roll']:+.2f}) |"
                    )
                lines.append("")
    else:
        lines.append("_Seção de impacto no modelo será preenchida automaticamente após a execução manual dos 3 treinos `BC-01 V2.1`._\n")

    lines.extend([
        "### 4.3 Recomendações para a Próxima Coleta e Validação Complementar",
        "- **Prioridade de coleta:** combinar **(a)** navegação controlada entre obstáculos e curvas/correções com comandos ativos de `pitch`, `roll` e `yaw` (para combater a alta neutralidade de 82–88% e o colapso em `pitch`/`roll`) e **(b)** descidas suaves moduladas em `throttle ∈ (0.05, 0.45)` (hoje < 1% do acervo), mantendo ciclos moderados de decolagem/pouso sem dominar excessivamente a fração de frames neutros.",
        "- **Ressalva científica obrigatória:** métricas agregadas offline na validação (`i5_c_controlled`) **não** comprovam que o modelo aprendeu a decolar, pousar ou pilotar em loop fechado.",
        "- **Proposta de validação complementar sem alterações no Explorer:** gravar 1–2 sessões curtas independentes no mapa Freestyle (45–60 s cada), aprová-las no fluxo oficial existente e, opcionalmente, registrar um arquivo externo auxiliar (fora do Explorer, sem cortes físicos) com intervalos `[t_inicio_s, t_fim_s]` identificados manualmente pelo pesquisador para avaliação estratificada de trechos específicos de interesse.",
        "",
    ])

    if payload["benchmark"]:
        lines.extend(["---", "", "## 5. Benchmark de Inferência (`batch_size = 1`)", "", format_benchmark_md(payload["benchmark"])])

    if payload["plots"]:
        lines.extend([
            "---",
            "",
            "## 6. Gráficos Comparativos Individuais (SVG)",
            "",
            *[f"- `plots/{fn}`" for fn in payload["plots"]],
        ])

    return "\n".join(lines) + "\n"


__all__ = ["compare_v1_vs_v2_1"]
