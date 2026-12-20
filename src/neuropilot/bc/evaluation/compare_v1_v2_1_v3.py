"""Three-way scientific comparison (BC-01 V1 vs V2.1 vs V3) across all seeds and validation sets (E05-I4.2).

Reuses aggregation, delta, resource, and per-seed collapse helpers from `compare_versions.py`.
Never mixes complementary validation results with historical validation `i5_c_controlled`.
Never treats autocorrelated frames as statistically independent observations.
"""

from __future__ import annotations

from html import escape
import json
from pathlib import Path
import time
from typing import Any, Mapping

from neuropilot.bc.config import TARGET_ORDER
from neuropilot.bc.evaluation.benchmark import format_benchmark_md
from neuropilot.bc.evaluation.compare_versions import (
    AXIS_METRIC_KEYS,
    DIAG_METRIC_KEYS,
    MACRO_METRIC_KEYS,
    _aggregate_group,
    _delta_dict,
    _extract_per_seed_collapse_rows,
    _extract_run_resource_row,
    _fmt,
    _fmt_delta,
    _load_history_csv,
    _ms,
)
from neuropilot.bc.evaluation.consolidate import discover_bc01_runs
from neuropilot.bc.evaluation.plots import plot_metric_comparison


def _plot_3way_learning_curves(
    runs_by_ver: Mapping[str, list[dict[str, Any]]],
    out_path: Path,
) -> Path:
    w, h = 940, 470
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        f'viewBox="0 0 {w} {h}" style="background:#ffffff;font-family:sans-serif;">',
        f'<text x="{w / 2:.1f}" y="28" text-anchor="middle" font-size="16" font-weight="bold" fill="#111827">'
        "Curvas de Aprendizado (Train tracejado / Val solido) — BC-01 V1 vs V2.1 vs V3</text>",
    ]
    x0, y0, pw, ph = 80, 62, 810, 310
    lines.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>')

    palette = {
        "V1": ("#93c5fd", "#2563eb"),
        "V2.1": ("#fdba74", "#ea580c"),
        "V3": ("#6ee7b7", "#059669"),
    }
    all_series: list[tuple[str, str, list[tuple[int, float]]]] = []
    for ver in ("V1", "V2.1", "V3"):
        tr_col, va_col = palette[ver]
        for r in sorted(runs_by_ver.get(ver, []), key=lambda x: int(x["seed"] or 0)):
            hist = _load_history_csv(Path(r["experiment_dir"]) / "training_history.csv")
            tr_pts = [(int(row["epoch"]), float(row["train_loss"])) for row in hist if row.get("train_loss") is not None]
            va_pts = [(int(row["epoch"]), float(row["val_loss"])) for row in hist if row.get("val_loss") is not None]
            if tr_pts:
                all_series.append((tr_col, "4,3", tr_pts))
            if va_pts:
                all_series.append((va_col, "", va_pts))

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

    lx, ly = x0, y0 + ph + 52
    for ver in ("V1", "V2.1", "V3"):
        tr_col, va_col = palette[ver]
        lines.append(f'<line x1="{lx}" y1="{ly - 4}" x2="{lx + 20}" y2="{ly - 4}" stroke="{va_col}" stroke-width="2.5"/>')
        lines.append(f'<text x="{lx + 26}" y="{ly}" font-size="12" fill="#1e293b">{ver} Val</text>')
        lx += 110
        lines.append(f'<line x1="{lx}" y1="{ly - 4}" x2="{lx + 20}" y2="{ly - 4}" stroke="{tr_col}" stroke-width="2.2" stroke-dasharray="4,3"/>')
        lines.append(f'<text x="{lx + 26}" y="{ly}" font-size="12" fill="#1e293b">{ver} Train</text>')
        lx += 130

    lines.append("</svg>")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def compare_v1_v2_1_v3(
    *,
    experiments_bc01_dir: Path,
    models_bc01_dir: Path,
    output_dir: Path,
    v1_regime: str = "full_train",
    v2_regime: str = "v2_1_full_train",
    v3_regime: str = "v3_full_train",
    dataset_comparison_json: Path | None = None,
    complementary_json: Path | None = None,
    benchmark_json: Path | None = None,
    export_md_path: Path | None = None,
) -> dict[str, Any]:
    """Build 3-way scientific comparison across V1, V2.1, and V3 + recalculated baselines + optional complementary vals."""
    all_runs = discover_bc01_runs(experiments_bc01_dir, models_bc01_dir)
    valid = [r for r in all_runs if r["status"] == "completed" and r["promotable"] and r["evaluation"] is not None]

    runs_by_ver = {
        "V1": [r for r in valid if r["regime"] == v1_regime],
        "V2.1": [r for r in valid if r["regime"] == v2_regime],
        "V3": [r for r in valid if r["regime"] == v3_regime],
    }
    agg_by_ver = {ver: _aggregate_group(runs) for ver, runs in runs_by_ver.items()}

    def _compute_deltas(src_ver: str, dst_ver: str) -> dict[str, Any]:
        if not runs_by_ver[src_ver] or not runs_by_ver[dst_ver]:
            return {"per_axis": {}, "macro": {}, "diagnostics_per_axis": {}}
        a1, a2 = agg_by_ver[src_ver], agg_by_ver[dst_ver]
        return {
            "per_axis": {
                ax: {mk: _delta_dict(a1["per_axis"][ax][mk]["mean"], a2["per_axis"][ax][mk]["mean"], mk) for mk in AXIS_METRIC_KEYS}
                for ax in TARGET_ORDER
            },
            "macro": {mk: _delta_dict(a1["macro"][mk]["mean"], a2["macro"][mk]["mean"], mk) for mk in MACRO_METRIC_KEYS},
            "diagnostics_per_axis": {
                ax: {dk: _delta_dict(a1["diagnostics_per_axis"][ax][dk]["mean"], a2["diagnostics_per_axis"][ax][dk]["mean"], dk) for dk in DIAG_METRIC_KEYS}
                for ax in TARGET_ORDER
            },
        }

    deltas_v3_vs_v1 = _compute_deltas("V1", "V3")
    deltas_v3_vs_v2 = _compute_deltas("V2.1", "V3")

    baselines_by_ver = {
        ver: ({k: runs[0]["evaluation"]["full_split"][k] for k in ("BC-00A", "BC-00B", "BC-00C")} if runs else None)
        for ver, runs in runs_by_ver.items()
    }
    any_run = next((runs[0] for runs in (runs_by_ver["V3"], runs_by_ver["V2.1"], runs_by_ver["V1"]) if runs), None)
    persistence_ref = any_run["evaluation"]["aligned_subset"]["BC-00D"] if any_run else None

    out_dir = Path(output_dir).resolve()
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    generated_plots: list[str] = []

    active_vers = [ver for ver in ("V1", "V2.1", "V3") if runs_by_ver[ver]]
    if len(active_vers) >= 2:
        comp_map: dict[str, Any] = {}
        ref_b_ver = "V3" if baselines_by_ver["V3"] else active_vers[-1]
        if baselines_by_ver[ref_b_ver]:
            comp_map[f"BC-00B ({ref_b_ver})"] = baselines_by_ver[ref_b_ver]["BC-00B"]
        for ver in active_vers:
            comp_map[f"BC-01 {ver}"] = {
                "per_axis": {ax: {mk: agg_by_ver[ver]["per_axis"][ax][mk]["mean"] for mk in AXIS_METRIC_KEYS} for ax in TARGET_ORDER}
            }
        for mk, lbl, fn in (
            ("mae", "MAE", "v1_v2_1_v3_mae.svg"),
            ("rmse", "RMSE", "v1_v2_1_v3_rmse.svg"),
            ("active_mae", "Active-MAE", "v1_v2_1_v3_active_mae.svg"),
        ):
            p = plot_metric_comparison(
                comp_map,
                metric_key=mk,
                title=f"BC-01 V1 vs V2.1 vs V3 (Media Sementes) — {lbl} (Val Historica N=602)",
                y_label=lbl,
                out_path=plots_dir / fn,
            )
            generated_plots.append(p.name)

        diag_map = {
            f"BC-01 {ver}": {
                "per_axis": {ax: {dk: agg_by_ver[ver]["diagnostics_per_axis"][ax][dk]["mean"] for dk in DIAG_METRIC_KEYS} for ax in TARGET_ORDER}
            }
            for ver in active_vers
        }
        for dk, lbl, fn in (
            ("pred_to_true_std_ratio", "Std Ratio (pred/real)", "v1_v2_1_v3_std_ratio.svg"),
            ("active_amplitude_ratio_pred_over_true", "Active Amplitude Ratio", "v1_v2_1_v3_active_amp_ratio.svg"),
        ):
            p = plot_metric_comparison(
                diag_map,
                metric_key=dk,
                title=f"Indicador de Colapso — {lbl}: BC-01 V1 vs V2.1 vs V3",
                y_label=lbl,
                out_path=plots_dir / fn,
            )
            generated_plots.append(p.name)

        p = _plot_3way_learning_curves(runs_by_ver, plots_dir / "v1_v2_1_v3_learning_curves.svg")
        generated_plots.append(p.name)

    ds_comp = json.loads(Path(dataset_comparison_json).read_text(encoding="utf-8")) if (dataset_comparison_json and Path(dataset_comparison_json).is_file()) else None
    comp_val = json.loads(Path(complementary_json).read_text(encoding="utf-8")) if (complementary_json and Path(complementary_json).is_file()) else None
    bench = json.loads(Path(benchmark_json).read_text(encoding="utf-8")) if (benchmark_json and Path(benchmark_json).is_file()) else None

    per_seed_collapse: list[dict[str, Any]] = []
    resources_by_ver: dict[str, list[dict[str, Any]]] = {}
    for ver in ("V1", "V2.1", "V3"):
        per_seed_collapse.extend(_extract_per_seed_collapse_rows(runs_by_ver[ver], ver))
        resources_by_ver[ver] = [_extract_run_resource_row(r) for r in sorted(runs_by_ver[ver], key=lambda x: int(x["seed"] or 0))]

    payload: dict[str, Any] = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runs_count": {ver: len(runs_by_ver[ver]) for ver in ("V1", "V2.1", "V3")},
        "aggregation_by_version": agg_by_ver,
        "deltas_v3_minus_v1": deltas_v3_vs_v1,
        "deltas_v3_minus_v2_1": deltas_v3_vs_v2,
        "resources_by_version": resources_by_ver,
        "per_seed_collapse_diagnostics": per_seed_collapse,
        "baselines_by_version": baselines_by_ver,
        "persistence_aligned_ref": persistence_ref,
        "complementary_validation": comp_val,
        "benchmark": bench,
        "plots": generated_plots,
    }

    md = _render_3way_report_md(payload, ds_comp=ds_comp, v3_runs=runs_by_ver["V3"])
    (out_dir / "bc01_v1_v2_1_v3_comparison.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    md_path = out_dir / "bc01_v1_v2_1_v3_comparison.md"
    txt_path = out_dir / "bc01_v1_v2_1_v3_comparison.txt"
    md_path.write_text(md, encoding="utf-8")
    txt_path.write_text(md, encoding="utf-8")
    if export_md_path is not None:
        ep = Path(export_md_path).resolve()
        ep.parent.mkdir(parents=True, exist_ok=True)
        ep.write_text(md, encoding="utf-8")

    payload["report_md_path"] = str(md_path)
    payload["report_txt_path"] = str(txt_path)
    return payload


def _render_3way_report_md(
    payload: Mapping[str, Any],
    *,
    ds_comp: Mapping[str, Any] | None,
    v3_runs: list[dict[str, Any]],
) -> str:
    rc = payload["runs_count"]
    agg = payload["aggregation_by_version"]

    lines = [
        "# NeuroPilot — E05-I4.2 | BC-01 V1 vs V2.1 vs V3: Relatório Comparativo Científico",
        "",
        f"- **Gerado em (UTC):** `{payload['generated_at_utc']}`",
        f"- **Execuções válidas:** `V1 = {rc['V1']}` sementes | `V2.1 = {rc['V2.1']}` sementes | `V3 = {rc['V3']}` sementes",
        "- **Arquitetura e hiperparâmetros congelados:** `CompactCNN` (`879.844` parâmetros), RGB `224×126`, `20 Hz`, `T = 1`, `SmoothL1Loss(beta=0.10, pesos iguais)`, `AdamW(lr=3e-4, wd=1e-4)`, `B=64`, `AMP FP16`, `dropout=0.1`, sem augmentation.",
        "- **Validação histórica (seleção de checkpoints):** `i5_c_controlled` (`N = 602` @ 20 Hz; `N = 601` alinhado à persistência). Holdouts `test` e `ood` permanecem bloqueados.",
        "- **Confundidores documentados:** a expansão de treino `7.207 → 13.209 → 36.629` amostras altera o número de atualizações do otimizador por época (`113 → 207 → 573` steps/época com `B=64`) e a normalização RGB (recalculada exclusivamente no treino de cada versão).",
        "- **Ressalva metodológica:** frames consecutivos a 20 Hz são autocorrelacionados e **não** constituem observações independentes para testes de hipótese. Métricas offline **não** comprovam capacidade de pilotagem autônoma em loop fechado.",
        "",
        "---",
        "",
        "## 1. Treinamento, Atualizações do Otimizador e Recursos por Semente",
        "",
        "| Versão | Run ID | Seed | Treino N | Batches/Época | Melhor Época | Steps até Best | Épocas | Best Val Loss | Final Train / Val | Tempo (s) | RAM RSS (MiB) | VRAM Aloc. (MiB) | Macro RMSE | Macro Act-MAE |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|",
    ]
    for ver in ("V1", "V2.1", "V3"):
        for r in payload["resources_by_version"][ver]:
            lines.append(
                f"| `{ver}` | `{r['run_id']}` | {r['seed']} | {r['train_samples'] or 'N/A'} | "
                f"{r['batches_per_epoch'] or 'N/A'} | {r['best_epoch']} | {r['optimizer_steps_to_best'] or 'N/A'} | "
                f"{r['epochs_completed']} | {_fmt(r['best_val_loss'])} | {_fmt(r['final_train_loss'])} / {_fmt(r['final_val_loss'])} | "
                f"{_fmt(r['total_time_s'], 1)} | {_fmt(r['peak_ram_rss_mib'], 1)} | {_fmt(r['peak_vram_allocated_mib'], 1)} | "
                f"{_fmt(r['macro_rmse'])} | {_fmt(r['macro_active_mae'])} |"
            )

    if rc["V3"] == 0:
        lines.extend([
            "",
            "> **Status experimental V3:** aguardando execução manual das 3 sementes (`bc01_v3_full_seed42`, `123`, `2026`) via Seção **I** de `training.txt`. Execute `scripts/compare_bc01_v3.py` ao final para preencher automaticamente todas as métricas e gráficos V3.",
        ])

    lines.extend([
        "",
        "---",
        "",
        "## 2. Desempenho na Validação Histórica (`i5_c_controlled`, `N = 602`): Baselines `BC-00` vs `V1` vs `V2.1` vs `V3`",
        "",
        "| Modelo | Eixo | MAE | RMSE | Bias | R² | Pearson r | Active-MAE | Active-RMSE | Neutral-MAE | Dir.Agree(Act) | NMAE | NRMSE |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for ver in ("V1", "V2.1", "V3"):
        bset = payload["baselines_by_version"].get(ver)
        if not bset:
            continue
        for b_id in ("BC-00A", "BC-00B", "BC-00C"):
            if ver != "V1" and b_id == "BC-00A":
                continue
            for ax in TARGET_ORDER:
                a = bset[b_id]["per_axis"][ax]
                lines.append(
                    f"| `{b_id}` ({ver}) | `{ax}` | {_fmt(a['mae'])} | {_fmt(a['rmse'])} | {_fmt(a['bias'])} | "
                    f"{_fmt(a['r2'])} | {_fmt(a['pearson_r'])} | {_fmt(a['active_mae'])} | {_fmt(a['active_rmse'])} | "
                    f"{_fmt(a['neutral_mae'])} | {_fmt(a['direction_agreement_active'])} | {_fmt(a['nmae'])} | {_fmt(a['nrmse'])} |"
                )
            mc = bset[b_id]["macro"]
            lines.append(
                f"| `{b_id}` ({ver}) | **Macro** | **{_fmt(mc['macro_mae'])}** | **{_fmt(mc['macro_rmse'])}** | — | — | — | "
                f"**{_fmt(mc['macro_active_mae'])}** | **{_fmt(mc['macro_active_rmse'])}** | **{_fmt(mc['macro_neutral_mae'])}** | "
                f"**{_fmt(mc['macro_direction_agreement_active'])}** | **{_fmt(mc['macro_nmae'])}** | **{_fmt(mc['macro_nrmse'])}** |"
            )

    for ver in ("V1", "V2.1", "V3"):
        n_s = rc[ver]
        if n_s == 0:
            continue
        a_ver = agg[ver]
        for ax in TARGET_ORDER:
            a = a_ver["per_axis"][ax]
            lines.append(
                f"| **`BC-01 {ver}`** | `{ax}` | {_ms(a['mae'], n_s)} | {_ms(a['rmse'], n_s)} | {_ms(a['bias'], n_s)} | "
                f"{_ms(a['r2'], n_s)} | {_ms(a['pearson_r'], n_s)} | {_ms(a['active_mae'], n_s)} | {_ms(a['active_rmse'], n_s)} | "
                f"{_ms(a['neutral_mae'], n_s)} | {_ms(a['direction_agreement_active'], n_s)} | {_ms(a['nmae'], n_s)} | {_ms(a['nrmse'], n_s)} |"
            )
        mc = a_ver["macro"]
        lines.append(
            f"| **`BC-01 {ver}`** | **Macro** | **{_ms(mc['macro_mae'], n_s)}** | **{_ms(mc['macro_rmse'], n_s)}** | — | — | — | "
            f"**{_ms(mc['macro_active_mae'], n_s)}** | **{_ms(mc['macro_active_rmse'], n_s)}** | **{_ms(mc['macro_neutral_mae'], n_s)}** | "
            f"**{_ms(mc['macro_direction_agreement_active'], n_s)}** | **{_ms(mc['macro_nmae'], n_s)}** | **{_ms(mc['macro_nrmse'], n_s)}** |"
        )

    if rc["V3"] > 0 and rc["V1"] > 0:
        for title_d, dmap in (("V3 − V1", payload["deltas_v3_minus_v1"]), ("V3 − V2.1", payload["deltas_v3_minus_v2_1"])):
            if not dmap.get("per_axis"):
                continue
            lines.extend([
                "",
                f"### Diferenças Diretas (`{title_d}`, Média entre Sementes)",
                "",
                "| Eixo | Δ MAE | Δ RMSE | Δ Active-MAE | Δ R² | Δ Pearson r | Δ Std Ratio | Δ Active Amp Ratio | Δ Smooth Ratio |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ])
            for ax in TARGET_ORDER:
                da = dmap["per_axis"][ax]
                dd = dmap["diagnostics_per_axis"][ax]
                lines.append(
                    f"| `{ax}` | {_fmt_delta(da['mae'])} | {_fmt_delta(da['rmse'])} | {_fmt_delta(da['active_mae'])} | "
                    f"{_fmt_delta(da['r2'])} | {_fmt_delta(da['pearson_r'])} | {_fmt_delta(dd['pred_to_true_std_ratio'], 3)} | "
                    f"{_fmt_delta(dd['active_amplitude_ratio_pred_over_true'], 3)} | {_fmt_delta(dd['step_smoothness_ratio_pred_over_true'], 3)} |"
                )
            dm = dmap["macro"]
            lines.append(
                f"| **Macro** | **{_fmt_delta(dm['macro_mae'])}** | **{_fmt_delta(dm['macro_rmse'])}** | **{_fmt_delta(dm['macro_active_mae'])}** | — | — | — | — | — |"
            )

    lines.extend([
        "",
        "---",
        "",
        "## 3. Diagnóstico Individual por Semente (Colapso e Variabilidade em TODAS as Sementes)",
        "",
        "| Versão | Seed | Eixo | RMSE | Active-MAE | R² | Pearson r | Std Ratio | Act. Amp Ratio | Pred Neutro% (Real%) | Smooth Ratio | Rapid Trans. MAE | Colapso (<0.25) |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|",
    ])
    for row in payload["per_seed_collapse_diagnostics"]:
        pn = f"{row['pred_neutral_pct']:.1f}% ({row['true_neutral_pct']:.1f}%)" if row["pred_neutral_pct"] is not None else "N/A"
        lines.append(
            f"| `{row['version']}` | {row['seed']} | `{row['axis']}` | {_fmt(row['rmse'])} | {_fmt(row['active_mae'])} | "
            f"{_fmt(row['r2'])} | {_fmt(row['pearson_r'])} | {_fmt(row['std_ratio'], 3)} | {_fmt(row['active_amp_ratio'], 3)} | "
            f"{pn} | {_fmt(row['smooth_ratio'], 3)} | {_fmt(row['rapid_transition_mae'])} | `{row['collapse_flag']}` |"
        )

    # Complementary validation section (strictly separated from historical validation)
    lines.extend([
        "",
        "---",
        "",
        "## 4. Validações Complementares (Separadas da Validação Histórica)",
        "",
    ])
    comp_val = payload.get("complementary_validation")
    if comp_val and comp_val.get("sessions_evaluated"):
        for sid, runs_map in comp_val["results_by_session"].items():
            lines.append(f"### Sessão complementar: `{sid}`")
            lines.append("")
            lines.append("| Run ID | Regime | Seed | Macro MAE | Macro RMSE | Macro Active-MAE | Thr StdRatio | Yaw StdRatio | Pitch StdRatio | Roll StdRatio |")
            lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
            for rid, data in sorted(runs_map.items()):
                mc = data["metrics"]["macro"]
                dp = data["diagnostics"]["per_axis"]
                lines.append(
                    f"| `{rid}` | `{data['regime']}` | {data['seed']} | {_fmt(mc['macro_mae'])} | {_fmt(mc['macro_rmse'])} | "
                    f"{_fmt(mc['macro_active_mae'])} | {_fmt(dp['throttle']['pred_to_true_std_ratio'], 3)} | "
                    f"{_fmt(dp['yaw']['pred_to_true_std_ratio'], 3)} | {_fmt(dp['pitch']['pred_to_true_std_ratio'], 3)} | "
                    f"{_fmt(dp['roll']['pred_to_true_std_ratio'], 3)} |"
                )
            lines.append("")
    else:
        lines.append(
            "_Nenhuma sessão complementar elegível (`val_takeoff_landing_01`, `val_obstacles_01`) avaliada até o momento. "
            "Quando gravadas e aprovadas, execute `scripts/evaluate_bc_complementary.py` e reexecute `scripts/compare_bc01_v3.py`._"
        )

    if v3_runs:
        top_errs = v3_runs[0]["evaluation"]["diagnostics"].get("top_errors", [])[:5]
        if top_errs:
            lines.extend([
                "",
                f"## 5. Inspeção Visual dos Maiores Erros na Validação (Referência `{v3_runs[0]['run_id']}`)",
                "",
                f"Grade visual salva em `experiments/behavioral_cloning/BC-01/{v3_runs[0]['run_id']}/plots/worst_val_errors_grid.png`.",
                "",
                "| Rank | Frame | Tempo (s) | Eixo Dominante | Norm Err | Real (T, Y, P, R) | Prev (T, Y, P, R) |",
                "|---:|---:|---:|---|---:|---|---|",
            ])
            for e in top_errs:
                yt, yp = e["y_true"], e["y_pred"]
                lines.append(
                    f"| {e['rank']} | {e['frame_id']} | {e['elapsed_s']:.2f} | `{e['dominant_axis']}` | "
                    f"{e['mean_normalized_abs_error']:.4f} | ({yt['throttle']:.2f}, {yt['yaw']:+.2f}, {yt['pitch']:+.2f}, {yt['roll']:+.2f}) | "
                    f"({yp['throttle']:.2f}, {yp['yaw']:+.2f}, {yp['pitch']:+.2f}, {yp['roll']:+.2f}) |"
                )

    if payload["benchmark"]:
        lines.extend(["", "---", "", "## 6. Benchmark de Inferência (`batch_size = 1`)", "", format_benchmark_md(payload["benchmark"])])

    if ds_comp:
        t3 = ds_comp["train_by_version"]["V3"]
        lines.extend([
            "",
            "---",
            "",
            "## 7. Resumo da Cobertura do Dataset V3",
            "",
            f"- **Amostras de treino V3 (20 Hz):** `{t3['n_samples']:,}` (`10` sessões Freestyle, `{t3['effective_duration_s']/60:.2f}` min, `573` batches/época).",
            f"- **Ativos V3:** `throttle={t3['per_axis']['throttle']['active_pct']:.1f}%`, `yaw={t3['per_axis']['yaw']['active_pct']:.1f}%`, `pitch={t3['per_axis']['pitch']['active_pct']:.1f}%`, `roll={t3['per_axis']['roll']['active_pct']:.1f}%`.",
            f"- **Detalhes completos e gráficos de dataset:** [`docs/behavioral_cloning/bc01_v3_dataset_comparison.md`](bc01_v3_dataset_comparison.md).",
        ])

    if payload["plots"]:
        lines.extend([
            "",
            "## 8. Gráficos Comparativos Individuais (SVG)",
            "",
            *[f"- `experiments/behavioral_cloning/BC-01/comparison_v1_v2_1_v3/plots/{fn}`" for fn in payload["plots"]],
        ])

    return "\n".join(lines) + "\n"


__all__ = ["compare_v1_v2_1_v3"]
