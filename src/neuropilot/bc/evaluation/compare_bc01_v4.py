"""Controlled comparison of BC-01 V3 (unweighted) vs V4-A, V4-B, V4-C (weighted losses, seed 42).

Evaluates all available runs using audited v2.0 metrics on BOTH:
- Full historical validation (`N = 602` targets, `i5_c_controlled`)
- Aligned `T=8` validation subset (`N = 595` identical targets)

Preserves unweighted regression, activity, episode, and direction metrics across all variants,
reports analytical weight participation vs realized loss contribution, and never compares raw
weighted losses directly across configurations with different weighting schemes.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

import numpy as np

from neuropilot.bc.config import TARGET_ORDER
from neuropilot.bc.dataset import BCDataset
from neuropilot.bc.evaluation.activity_metrics import (
    ACTIVITY_METRICS_VERSION,
    compute_activity_and_natural_piloting_metrics,
)
from neuropilot.bc.evaluation.architecture_comparison import (
    _evaluate_run_on_target_keys,
    _load_predictions_parquet,
)
from neuropilot.bc.evaluation.bc01_eval import (
    COMMON_ALIGNMENT_SEQ_LENGTH,
    _load_history_csv,
    _load_train_targets_for_baselines,
    verify_predictions_parquet_integrity,
)
from neuropilot.bc.evaluation.diagnostics import compute_prediction_diagnostics
from neuropilot.bc.evaluation.event_metrics import EVENT_METRICS_VERSION, evaluate_temporal_events
from neuropilot.bc.evaluation.metrics import enforce_split_access, evaluate_predictions
from neuropilot.bc.evaluation.plots import plot_metric_comparison
from neuropilot.bc.snapshot import load_and_verify_snapshot
from neuropilot.bc.training.losses import compute_dataset_weighting_diagnostics

V4_VARIANTS: tuple[dict[str, Any], ...] = (
    {
        "key": "V3",
        "label": "BC-01 V3 (Unweighted, seed 42)",
        "run_id": "bc01_v3_full_seed42",
        "axis_weights": (1.0, 1.0, 1.0, 1.0),
        "active_weight": 1.0,
        "neutral_weight": 1.0,
    },
    {
        "key": "V4-A",
        "label": "BC-01 V4-A (Activity 3x, seed 42)",
        "run_id": "bc01_v4a_activity_seed42",
        "axis_weights": (1.0, 1.0, 1.0, 1.0),
        "active_weight": 3.0,
        "neutral_weight": 1.0,
    },
    {
        "key": "V4-B",
        "label": "BC-01 V4-B (Axis 2x P/R, seed 42)",
        "run_id": "bc01_v4b_axis_seed42",
        "axis_weights": (1.0, 1.0, 2.0, 2.0),
        "active_weight": 1.0,
        "neutral_weight": 1.0,
    },
    {
        "key": "V4-C",
        "label": "BC-01 V4-C (Combined 2x P/R + 3x Act, seed 42)",
        "run_id": "bc01_v4c_combined_seed42",
        "axis_weights": (1.0, 1.0, 2.0, 2.0),
        "active_weight": 3.0,
        "neutral_weight": 1.0,
    },
)


def _fmt(v: float | None, digits: int = 4) -> str:
    return "N/A" if v is None else f"{v:.{digits}f}"


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k) for k in fieldnames})


def _plot_v4_unweighted_val_curves(
    histories_by_key: Mapping[str, list[dict[str, Any]]],
    out_path: Path,
    title: str = "Curvas de Validacao Nao Ponderada (SmoothL1 beta=0.10) — BC-01 V3 vs V4-A/B/C (Seed 42)",
) -> Path:
    w, h = 920, 440
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        'style="background:#ffffff;font-family:sans-serif;">',
        f'<text x="{w / 2:.1f}" y="28" text-anchor="middle" font-size="16" font-weight="bold" fill="#111827">'
        f"{title}</text>",
    ]
    x0, y0, pw, ph = 80, 60, 790, 290
    lines.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>')
    colors = {"V3": "#64748b", "V4-A": "#2563eb", "V4-B": "#ea580c", "V4-C": "#059669", "V5-A": "#dc2626", "V5-B": "#9333ea"}
    series: list[tuple[str, str, list[tuple[int, float]]]] = []
    for k, hist in histories_by_key.items():
        pts = [(int(r["epoch"]), float(r["val_loss"])) for r in hist if r.get("val_loss") is not None]
        if pts:
            series.append((k, colors.get(k, "#dc2626"), pts))
    if not series:
        lines.append(f'<text x="{w / 2:.1f}" y="{h / 2:.1f}" text-anchor="middle" font-size="13" fill="#64748b">Sem historico disponivel</text>')
        lines.append("</svg>")
        out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        return out_path

    max_ep = max(max(ep for ep, _ in pts) for _, _, pts in series)
    max_y = max(max(max(v for _, v in pts) for _, _, pts in series) * 1.12, 0.05)
    for k in range(5):
        frac = k / 4.0
        gy = y0 + ph - frac * ph
        lines.append(f'<line x1="{x0}" y1="{gy:.1f}" x2="{x0 + pw}" y2="{gy:.1f}" stroke="#e2e8f0"/>')
        lines.append(f'<text x="{x0 - 8}" y="{gy + 4:.1f}" text-anchor="end" font-size="11" fill="#475569">{frac * max_y:.3f}</text>')
    for label, col, pts in series:
        poly = [
            f"{x0 + ((ep - 1) / max(max_ep - 1, 1)) * pw if max_ep > 1 else x0 + pw * 0.5:.1f},{y0 + ph - (v / max_y) * ph:.1f}"
            for ep, v in pts
        ]
        if len(poly) >= 2:
            lines.append(f'<polyline fill="none" stroke="{col}" stroke-width="2.2" opacity="0.9" points="{" ".join(poly)}"/>')
    lines.append(f'<text x="{x0}" y="{y0 + ph + 18}" font-size="11" fill="#475569">Epoch 1</text>')
    lines.append(f'<text x="{x0 + pw}" y="{y0 + ph + 18}" text-anchor="end" font-size="11" fill="#475569">Epoch {max_ep}</text>')
    lx, ly = x0, y0 + ph + 48
    for label, col, _ in series:
        lines.append(f'<line x1="{lx}" y1="{ly - 4}" x2="{lx + 20}" y2="{ly - 4}" stroke="{col}" stroke-width="2.5"/>')
        lines.append(f'<text x="{lx + 26}" y="{ly}" font-size="12" fill="#1e293b">{label}</text>')
        lx += 130
    lines.append("</svg>")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def compare_bc01_v3_vs_v4(
    *,
    snapshot_dir: Path,
    sessions_root: Path,
    experiments_bc01_dir: Path,
    models_bc01_dir: Path,
    output_dir: Path,
    eval_split: str = "val",
    allow_holdout_eval: bool = False,
    export_md_path: Path | None = None,
) -> dict[str, Any]:
    """Compare BC-01 V3 vs V4-A/B/C (seed 42) on full (N=602) and aligned (N=595) targets."""
    enforce_split_access(eval_split, allow_holdout_eval=allow_holdout_eval)
    snap_path = Path(snapshot_dir).resolve()
    sess_path = Path(sessions_root).resolve()
    exp_dir = Path(experiments_bc01_dir).resolve()
    mod_dir = Path(models_bc01_dir).resolve()
    out_dir = Path(output_dir).resolve()
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    manifest = load_and_verify_snapshot(snap_path, sessions_root=sess_path, verify_source_eligibility=True)
    target_hz = int(manifest["config"]["sampling"]["target_hz"])
    nominal_dt_ms = 1000.0 / float(target_hz)

    # Analytical training weighting diagnostics on exact V3 training targets
    y_train = _load_train_targets_for_baselines(snap_path, frozenset())
    analytical_weighting: dict[str, Any] = {}
    for spec in V4_VARIANTS:
        analytical_weighting[spec["key"]] = compute_dataset_weighting_diagnostics(
            y_train,
            axis_weights=spec["axis_weights"],
            active_weight=spec["active_weight"],
            neutral_weight=spec["neutral_weight"],
        )

    # Reference keys for full (T=1, N=602) and aligned (T=8, N=595)
    t1_ds = BCDataset(snap_path, split=eval_split, sequence_length=1, normalize=False, verify_source_eligibility=False, manifest=manifest)
    t1_meta = [t1_ds.get_sample_metadata(i) for i in range(len(t1_ds))]
    full_keys = [(m["session_id"], int(m["segment_id"]), int(m["frame_id"]), int(m["capture_ns"])) for m in t1_meta]
    full_y_true = np.asarray([[m["throttle"], m["yaw"], m["pitch"], m["roll"]] for m in t1_meta], dtype=np.float64)

    t8_ds = BCDataset(
        snap_path, split=eval_split, sequence_length=COMMON_ALIGNMENT_SEQ_LENGTH, normalize=False, verify_source_eligibility=False, manifest=manifest
    )
    t8_meta = [t8_ds.get_sample_metadata(i) for i in range(len(t8_ds))]
    aligned_keys = [(m["session_id"], int(m["segment_id"]), int(m["frame_id"]), int(m["capture_ns"])) for m in t8_meta]
    aligned_y_true = np.asarray([[m["throttle"], m["yaw"], m["pitch"], m["roll"]] for m in t8_meta], dtype=np.float64)

    results_by_key: dict[str, Any] = {}
    histories_by_key: dict[str, list[dict[str, Any]]] = {}
    available_keys: list[str] = []
    pending_keys: list[str] = []
    summary_rows: list[dict[str, Any]] = []
    per_axis_rows: list[dict[str, Any]] = []

    for spec in V4_VARIANTS:
        k = spec["key"]
        run_exp = exp_dir / spec["run_id"]
        run_mod = mod_dir / spec["run_id"]
        state_p = run_exp / "run_state.json"
        pred_p = run_exp / "predictions.parquet"
        if not (state_p.is_file() and pred_p.is_file()):
            pending_keys.append(k)
            results_by_key[k] = {"status": "pending_manual_training", "run_id": spec["run_id"]}
            summary_rows.append({"variant": k, "run_id": spec["run_id"], "status": "pending_manual_training"})
            continue

        state = json.loads(state_p.read_text(encoding="utf-8"))
        if state.get("status") != "completed" or not state.get("promotable", False):
            pending_keys.append(k)
            results_by_key[k] = {"status": state.get("status", "not_ready"), "run_id": spec["run_id"]}
            summary_rows.append({"variant": k, "run_id": spec["run_id"], "status": state.get("status", "not_ready")})
            continue

        eval_p = run_exp / "evaluation.json"
        eval_meta = json.loads(eval_p.read_text(encoding="utf-8")) if eval_p.is_file() else {}
        pred_integrity = verify_predictions_parquet_integrity(pred_p, eval_meta)
        pdata = _load_predictions_parquet(pred_p)
        eval_full = _evaluate_run_on_target_keys(pdata, full_keys, full_y_true, nominal_dt_ms=nominal_dt_ms)
        eval_full.pop("y_pred", None)
        eval_aligned = _evaluate_run_on_target_keys(pdata, aligned_keys, aligned_y_true, nominal_dt_ms=nominal_dt_ms)
        eval_aligned.pop("y_pred", None)

        hist = _load_history_csv(run_exp / "training_history.csv")
        histories_by_key[k] = hist
        loss_contrib_p = run_exp / "loss_contributions.json"
        loss_contrib = json.loads(loss_contrib_p.read_text(encoding="utf-8")) if loss_contrib_p.is_file() else []
        model_metrics = (
            json.loads((run_mod / "metrics.json").read_text(encoding="utf-8"))
            if (run_mod / "metrics.json").is_file()
            else {}
        )

        collapse_full = sum(1 for ax in TARGET_ORDER if eval_full["diagnostics"]["per_axis"][ax]["collapse_flag_low_std"])
        results_by_key[k] = {
            "status": "evaluated",
            "run_id": spec["run_id"],
            "best_epoch": model_metrics.get("best_epoch"),
            "best_val_unweighted_loss": model_metrics.get("best_val_loss"),
            "best_diag_weighted_epoch": model_metrics.get("best_diag_weighted_epoch"),
            "best_diag_active_mae_epoch": model_metrics.get("best_diag_active_mae_epoch"),
            "predictions_integrity": pred_integrity,
            "collapse_axes_full": collapse_full,
            "full_602": eval_full,
            "aligned_595": eval_aligned,
            "realized_loss_contributions_last_epoch": loss_contrib[-1] if loss_contrib else None,
        }
        available_keys.append(k)

        for pop_name, ev_obj in (("full_602", eval_full), ("aligned_595", eval_aligned)):
            mc = ev_obj["regression"]["macro"]
            am = ev_obj["activity_metrics"]["macro"]
            em = ev_obj["event_metrics"]["macro"]
            summary_rows.append({
                "variant": k,
                "run_id": spec["run_id"],
                "status": "evaluated",
                "population": pop_name,
                "n_samples": ev_obj["n_samples"],
                "macro_mae": mc["macro_mae"],
                "macro_rmse": mc["macro_rmse"],
                "macro_active_mae": mc["macro_active_mae"],
                "macro_active_rmse": mc["macro_active_rmse"],
                "macro_neutral_mae": mc["macro_neutral_mae"],
                "macro_active_f1": am["macro_active_f1"],
                "pitch_roll_active_f1": am["pitch_roll_active_f1"],
                "macro_event_f1": em["macro_event_f1"],
                "pitch_roll_event_f1": em["pitch_roll_event_f1"],
                "collapse_axes": sum(1 for ax in TARGET_ORDER if ev_obj["diagnostics"]["per_axis"][ax]["collapse_flag_low_std"]),
            })
            for ax in TARGET_ORDER:
                ra = ev_obj["regression"]["per_axis"][ax]
                da = ev_obj["diagnostics"]["per_axis"][ax]
                aa = ev_obj["activity_metrics"]["per_axis"][ax]
                ea = ev_obj["event_metrics"]["per_axis"][ax]
                di = aa["direction_and_intensity"]
                per_axis_rows.append({
                    "variant": k,
                    "population": pop_name,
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
                    "dir_acc_true_active": di["direction_accuracy_on_true_active"],
                    "dir_acc_both_active": di["direction_accuracy_on_both_active"],
                    "event_precision": ea["event_precision"],
                    "event_recall": ea["event_recall"],
                    "event_f1": ea["event_f1"],
                    "onset_delay_mean_ms": ea["onset_delay_ms"]["mean"],
                    "onset_delay_max_abs_ms": ea["onset_delay_ms"]["max_abs_ms"],
                })

    _write_csv(
        out_dir / "v3_vs_v4_summary.csv",
        [
            "variant", "run_id", "status", "population", "n_samples",
            "macro_mae", "macro_rmse", "macro_active_mae", "macro_active_rmse", "macro_neutral_mae",
            "macro_active_f1", "pitch_roll_active_f1", "macro_event_f1", "pitch_roll_event_f1", "collapse_axes",
        ],
        summary_rows,
    )
    _write_csv(
        out_dir / "v3_vs_v4_per_axis.csv",
        [
            "variant", "population", "axis", "mae", "rmse", "active_mae", "active_rmse", "neutral_mae",
            "r2", "pearson_r", "std_ratio", "active_amp_ratio", "collapse_low_std",
            "active_precision", "active_recall", "active_f1", "false_activation_rate",
            "dir_acc_true_active", "dir_acc_both_active",
            "event_precision", "event_recall", "event_f1", "onset_delay_mean_ms", "onset_delay_max_abs_ms",
        ],
        per_axis_rows,
    )

    generated_plots: list[str] = []
    if available_keys:
        reg_map = {k: results_by_key[k]["full_602"]["regression"] for k in available_keys}
        for mk, lbl, fn in (
            ("mae", "MAE", "v3_vs_v4_mae.svg"),
            ("rmse", "RMSE", "v3_vs_v4_rmse.svg"),
            ("active_mae", "Active-MAE", "v3_vs_v4_active_mae.svg"),
        ):
            p = plot_metric_comparison(
                reg_map,
                metric_key=mk,
                title=f"BC-01 V3 vs V4-A/B/C (Seed 42, Val N={len(full_keys)}) — {lbl}",
                y_label=lbl,
                out_path=plots_dir / fn,
            )
            generated_plots.append(p.name)

        act_evt_map = {
            k: {
                "per_axis": {
                    ax: {
                        "std_ratio": results_by_key[k]["full_602"]["diagnostics"]["per_axis"][ax]["pred_to_true_std_ratio"],
                        "active_f1": results_by_key[k]["full_602"]["activity_metrics"]["per_axis"][ax]["active_f1"],
                        "event_f1": results_by_key[k]["full_602"]["event_metrics"]["per_axis"][ax]["event_f1"],
                    }
                    for ax in TARGET_ORDER
                }
            }
            for k in available_keys
        }
        for mk, lbl, fn in (
            ("std_ratio", "Std Ratio", "v3_vs_v4_std_ratio.svg"),
            ("active_f1", "Active F1 (v2.0)", "v3_vs_v4_active_f1.svg"),
            ("event_f1", "Event F1 (±150ms, v2.0)", "v3_vs_v4_event_f1.svg"),
        ):
            p = plot_metric_comparison(
                act_evt_map,
                metric_key=mk,
                title=f"BC-01 V3 vs V4-A/B/C (Seed 42, Val N={len(full_keys)}) — {lbl}",
                y_label=lbl,
                out_path=plots_dir / fn,
            )
            generated_plots.append(p.name)

        p = _plot_v4_unweighted_val_curves(histories_by_key, plots_dir / "v3_vs_v4_val_unweighted_curves.svg")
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
        "full_eval_n_samples": len(full_keys),
        "aligned_eval_n_samples": len(aligned_keys),
        "available_variants": available_keys,
        "pending_variants": pending_keys,
        "analytical_train_weighting_diagnostics": analytical_weighting,
        "results_by_variant": results_by_key,
        "plots": generated_plots,
    }

    md = _render_v4_report_md(payload)
    (out_dir / "bc01_v3_vs_v4_comparison.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out_dir / "bc01_v3_vs_v4_comparison.md").write_text(md, encoding="utf-8")
    (out_dir / "bc01_v3_vs_v4_comparison.txt").write_text(md, encoding="utf-8")
    if export_md_path is not None:
        ep = Path(export_md_path).resolve()
        ep.parent.mkdir(parents=True, exist_ok=True)
        ep.write_text(md, encoding="utf-8")
    return payload


def _render_v4_report_md(payload: dict[str, Any]) -> str:
    n_full = payload["full_eval_n_samples"]
    n_al = payload["aligned_eval_n_samples"]
    lines = [
        "# NeuroPilot — E05-I6.1 | Comparação BC-01 V3 vs V4-A / V4-B / V4-C (Seed 42, Métricas v2.0)",
        "",
        f"- **Gerado em (UTC):** `{payload['generated_at_utc']}`",
        f"- **Snapshot V3:** `{payload['snapshot_id']}` (`digest={payload['snapshot_manifest_digest'][:16]}…`)",
        f"- **Arquitetura fixa:** `CompactCNN` (`879.844` parâmetros, `T=1`, `20 Hz`, `224×126`, `seed=42`, inicialização do zero)",
        f"- **Variantes disponíveis:** `{payload['available_variants']}` | **Pendentes:** `{payload['pending_variants']}`",
        f"- **Populações:** Validação histórica completa (`N={n_full}`) e alinhada `T=8` (`N={n_al}`). Holdouts `test`/`ood` bloqueados.",
        "",
        "> **Nota metodológica:** Valores de loss ponderada não devem ser comparados diretamente entre configurações com pesos diferentes. Todas as comparações abaixo utilizam métricas **não ponderadas** e a política auditada v2.0.",
        "",
        "## 1. Participação Efetiva dos Pesos no Treinamento V3 Real (`N = 36.629`)",
        "",
        "| Variante | Pesos Eixo `(T,Y,P,R)` | Mult. Act/Neut | Peso Médio | Ativo / Neutro (%) | Share Throttle | Share Yaw | Share Pitch | Share Roll |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for spec in V4_VARIANTS:
        k = spec["key"]
        d = payload["analytical_train_weighting_diagnostics"][k]
        ov = d["overall"]
        pa = d["per_axis"]
        lines.append(
            f"| `{k}` | `{list(spec['axis_weights'])}` | `{spec['active_weight']}/{spec['neutral_weight']}` | "
            f"{ov['mean_element_weight']:.3f} | {ov['effective_active_weight_share']*100:.1f}% / {ov['effective_neutral_weight_share']*100:.1f}% | "
            f"{pa['throttle']['effective_weight_share_of_objective']*100:.2f}% | "
            f"{pa['yaw']['effective_weight_share_of_objective']*100:.2f}% | "
            f"{pa['pitch']['effective_weight_share_of_objective']*100:.2f}% | "
            f"{pa['roll']['effective_weight_share_of_objective']*100:.2f}% |"
        )

    for pop_title, pop_key, n_pop in (
        ("2. Validação Histórica Completa", "full_602", n_full),
        ("3. Validação Alinhada `T=8`", "aligned_595", n_al),
    ):
        lines.extend([
            "",
            f"## {pop_title} (`N = {n_pop}`)",
            "",
            "| Variante | Best Ep (Unw) | Macro MAE | Macro RMSE | Macro Active-MAE | Macro Neutral-MAE | Macro Act F1 | Pitch+Roll Act F1 | Macro Evt F1 (±150ms) | Pitch+Roll Evt F1 | Colapso |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for spec in V4_VARIANTS:
            k = spec["key"]
            r = payload["results_by_variant"][k]
            if r.get("status") != "evaluated":
                lines.append(f"| `{k}` | — | _pendente_ | _pendente_ | _pendente_ | _pendente_ | _pendente_ | _pendente_ | _pendente_ | _pendente_ | — |")
                continue
            ev = r[pop_key]
            mc = ev["regression"]["macro"]
            am = ev["activity_metrics"]["macro"]
            em = ev["event_metrics"]["macro"]
            col = sum(1 for ax in TARGET_ORDER if ev["diagnostics"]["per_axis"][ax]["collapse_flag_low_std"])
            lines.append(
                f"| **`{k}`** | {r.get('best_epoch') or '—'} | {_fmt(mc['macro_mae'])} | {_fmt(mc['macro_rmse'])} | "
                f"{_fmt(mc['macro_active_mae'])} | {_fmt(mc['macro_neutral_mae'])} | "
                f"{_fmt(am['macro_active_f1'], 3)} | {_fmt(am['pitch_roll_active_f1'], 3)} | "
                f"{_fmt(em['macro_event_f1'], 3)} | {_fmt(em['pitch_roll_event_f1'], 3)} | {col}/4 |"
            )

    lines.extend([
        "",
        f"## 4. Detalhamento por Eixo — Foco em Pitch e Roll (Validação Completa `N = {n_full}`)",
        "",
        "| Variante | Eixo | MAE | Active-MAE | Neutral-MAE | Pearson r | Std Ratio | Act Prec | Act Rec | Active F1 | FAR | Dir Acc (Act) | Evt F1 (±150ms) | Onset Delay (ms) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for k in payload["available_variants"]:
        ev = payload["results_by_variant"][k]["full_602"]
        for ax in TARGET_ORDER:
            ra = ev["regression"]["per_axis"][ax]
            da = ev["diagnostics"]["per_axis"][ax]
            aa = ev["activity_metrics"]["per_axis"][ax]
            ea = ev["event_metrics"]["per_axis"][ax]
            di = aa["direction_and_intensity"]
            lines.append(
                f"| `{k}` | `{ax}` | {_fmt(ra['mae'])} | {_fmt(ra['active_mae'])} | {_fmt(ra['neutral_mae'])} | "
                f"{_fmt(ra['pearson_r'], 3)} | {_fmt(da['pred_to_true_std_ratio'], 3)} | "
                f"{_fmt(aa['active_precision'], 3)} | {_fmt(aa['active_recall'], 3)} | {_fmt(aa['active_f1'], 3)} | "
                f"{_fmt(aa['false_activation_rate'], 3)} | {_fmt(di['direction_accuracy_on_true_active'], 3)} | "
                f"{_fmt(ea['event_f1'], 3)} | {_fmt(ea['onset_delay_ms']['mean'], 1)} |"
            )

    lines.extend([
        "",
        "## 5. Gráficos SVG Gerados",
        "",
    ])
    for p in payload["plots"]:
        lines.append(f"- `plots/{p}`")

    lines.extend([
        "",
        "## 6. Ressalvas Científicas",
        "- Maior atividade prevista ou maior Std Ratio isoladamente **não** constituem evidência de melhoria sem ganhos combinados em Active-MAE, direção, timing e controle de ativações espúrias (FAR).",
        "- Frames sequenciais a 20 Hz são autocorrelacionados; não aplicar testes de significância assumindo independência.",
        "- Métricas offline não comprovam capacidade de pilotagem autônoma em loop fechado.",
    ])
    return "\n".join(lines) + "\n"


__all__ = [
    "V4_VARIANTS",
    "compare_bc01_v3_vs_v4",
]
