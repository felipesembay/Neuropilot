"""Multi-run consolidation and external-analysis report generator for BC-01 (E05-I4)."""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np

from neuropilot.bc.config import TARGET_ORDER
from neuropilot.bc.evaluation.benchmark import format_benchmark_md
from neuropilot.bc.evaluation.plots import plot_metric_comparison


def _fmt(v: float | None, digits: int = 4) -> str:
    return "N/A" if v is None else f"{v:.{digits}f}"


def _mean_std(vals: Sequence[float | None]) -> tuple[float | None, float | None]:
    clean = [float(v) for v in vals if v is not None and np.isfinite(v)]
    if not clean:
        return None, None
    arr = np.asarray(clean, dtype=np.float64)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if arr.size >= 2 else 0.0
    return mean, std


def discover_bc01_runs(
    experiments_bc01_dir: Path,
    models_bc01_dir: Path | None = None,
    *,
    explicit_run_ids: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Discover BC-01 runs, inspecting `run_state.json`, `evaluation.json`, and `metrics.json`."""
    exp_root = Path(experiments_bc01_dir).resolve()
    mod_root = Path(models_bc01_dir).resolve() if models_bc01_dir is not None else None
    if not exp_root.is_dir():
        return []

    if explicit_run_ids:
        candidates = [exp_root / rid for rid in explicit_run_ids]
    else:
        skip_dirs = {
            "consolidated",
            "consolidated_v2_1",
            "consolidated_v3",
            "comparison_v1_vs_v2_1",
            "comparison_v1_v2_1_v3",
            "comparison_v3_vs_v4",
            "v2_1_dataset_analysis",
            "v3_dataset_analysis",
        }
        candidates = sorted(
            [p for p in exp_root.iterdir() if p.is_dir() and p.name not in skip_dirs],
            key=lambda p: p.name,
        )

    runs: list[dict[str, Any]] = []
    for run_dir in candidates:
        if not run_dir.is_dir():
            continue
        state_p = run_dir / "run_state.json"
        eval_p = run_dir / "evaluation.json"
        if not state_p.is_file() and not eval_p.is_file():
            continue

        run_state = json.loads(state_p.read_text(encoding="utf-8")) if state_p.is_file() else {}
        evaluation = json.loads(eval_p.read_text(encoding="utf-8")) if eval_p.is_file() else None

        model_dir = Path(run_state["model_dir"]) if run_state.get("model_dir") else (
            (mod_root / run_dir.name) if mod_root is not None else None
        )
        model_metrics = None
        model_config = None
        training_config = None
        if model_dir is not None and model_dir.is_dir():
            mm = model_dir / "metrics.json"
            mc = model_dir / "model_config.json"
            tc = model_dir / "training_config.json"
            if mm.is_file():
                model_metrics = json.loads(mm.read_text(encoding="utf-8"))
            if mc.is_file():
                model_config = json.loads(mc.read_text(encoding="utf-8"))
            if tc.is_file():
                training_config = json.loads(tc.read_text(encoding="utf-8"))

        status = str(run_state.get("status", "unknown"))
        promotable = bool(run_state.get("promotable", False))
        runs.append({
            "run_id": run_dir.name,
            "experiment_dir": str(run_dir),
            "model_dir": str(model_dir) if model_dir is not None else None,
            "status": status,
            "promotable": promotable,
            "regime": str(run_state.get("regime") or (evaluation or {}).get("regime") or "unknown"),
            "seed": run_state.get("seed", (evaluation or {}).get("seed")),
            "run_state": run_state,
            "evaluation": evaluation,
            "model_metrics": model_metrics,
            "model_config": model_config,
            "training_config": training_config,
        })
    return runs


def consolidate_bc01_runs(
    *,
    experiments_bc01_dir: Path,
    models_bc01_dir: Path,
    output_dir: Path,
    benchmark_json: Path | None = None,
    explicit_run_ids: Sequence[str] | None = None,
    export_md_path: Path | None = None,
    primary_regime: str = "full_train",
) -> dict[str, Any]:
    """Aggregate all valid BC-01 runs (full-train seeds + optional ablation) and write a self-contained report."""
    runs = discover_bc01_runs(
        experiments_bc01_dir,
        models_bc01_dir,
        explicit_run_ids=explicit_run_ids,
    )
    out_dir = Path(output_dir).resolve()
    plots_dir = out_dir / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    valid_runs = [
        r for r in runs
        if r["status"] == "completed" and r["promotable"] and r["evaluation"] is not None
    ]
    non_valid_runs = [r for r in runs if r not in valid_runs]

    full_runs = [r for r in valid_runs if r["regime"] == primary_regime]
    ablation_runs = [r for r in valid_runs if r["regime"] == "no_i5_d_freeflight"] if primary_regime == "full_train" else []

    # Aggregate full_train seeds (mean ± std across seeds)
    seed_agg_per_axis: dict[str, dict[str, dict[str, float | None]]] = {}
    seed_agg_macro: dict[str, dict[str, float | None]] = {}
    metric_keys_axis = (
        "mae", "mse", "rmse", "bias", "r2", "pearson_r",
        "active_mae", "active_rmse", "neutral_mae",
        "direction_agreement_active", "nmae", "nrmse",
    )
    metric_keys_macro = (
        "macro_mae", "macro_rmse", "macro_active_mae", "macro_active_rmse",
        "macro_neutral_mae", "macro_nmae", "macro_nrmse", "macro_direction_agreement_active",
    )

    if full_runs:
        for ax in TARGET_ORDER:
            seed_agg_per_axis[ax] = {}
            for mk in metric_keys_axis:
                vals = [r["evaluation"]["full_split"]["BC-01"]["per_axis"][ax].get(mk) for r in full_runs]
                mean, std = _mean_std(vals)
                seed_agg_per_axis[ax][mk] = {"mean": mean, "std": std}
        for mk in metric_keys_macro:
            vals = [r["evaluation"]["full_split"]["BC-01"]["macro"].get(mk) for r in full_runs]
            mean, std = _mean_std(vals)
            seed_agg_macro[mk] = {"mean": mean, "std": std}

    # Reference baselines from first valid full_train run (same N=602 val split)
    ref_baselines_full = full_runs[0]["evaluation"]["full_split"] if full_runs else (
        valid_runs[0]["evaluation"]["full_split"] if valid_runs else None
    )
    ref_baselines_aligned = full_runs[0]["evaluation"]["aligned_subset"] if full_runs else (
        valid_runs[0]["evaluation"]["aligned_subset"] if valid_runs else None
    )

    # Generate comparison SVG plots
    generated_plots: list[str] = []
    if len(full_runs) >= 1:
        seed_map = {
            f"BC-01 (seed {r['seed']})": r["evaluation"]["full_split"]["BC-01"]
            for r in sorted(full_runs, key=lambda x: int(x["seed"] or 0))
        }
        p = plot_metric_comparison(
            seed_map,
            metric_key="rmse",
            title="BC-01 Full Train — Comparacao entre Sementes (RMSE na Validacao)",
            y_label="RMSE",
            out_path=plots_dir / "seed_comparison_rmse.svg",
        )
        generated_plots.append(p.name)
        p = plot_metric_comparison(
            seed_map,
            metric_key="active_mae",
            title="BC-01 Full Train — Comparacao entre Sementes (Active-MAE na Validacao)",
            y_label="Active-MAE",
            out_path=plots_dir / "seed_comparison_active_mae.svg",
        )
        generated_plots.append(p.name)

        # Mean BC-01 vs constant baselines
        mean_bc01_struct = {
            "per_axis": {
                ax: {mk: seed_agg_per_axis[ax][mk]["mean"] for mk in metric_keys_axis}
                for ax in TARGET_ORDER
            }
        }
        comp_baselines = {
            "BC-00A": ref_baselines_full["BC-00A"],
            "BC-00B": ref_baselines_full["BC-00B"],
            "BC-00C": ref_baselines_full["BC-00C"],
            "BC-01": mean_bc01_struct,
        }
        for mk, lbl, fn in (
            ("rmse", "RMSE", "baselines_vs_bc01_rmse.svg"),
            ("active_mae", "Active-MAE", "baselines_vs_bc01_active_mae.svg"),
        ):
            p = plot_metric_comparison(
                comp_baselines,
                metric_key=mk,
                title=f"Baselines Constantes vs BC-01 (Media Sementes) — {lbl} (Val N=602)",
                y_label=lbl,
                out_path=plots_dir / fn,
            )
            generated_plots.append(p.name)

    # Ablation comparison (matching seed 42 when available)
    full_seed42 = next((r for r in full_runs if r["seed"] == 42), full_runs[0] if full_runs else None)
    abl_seed42 = next((r for r in ablation_runs if r["seed"] == 42), ablation_runs[0] if ablation_runs else None)
    if full_seed42 is not None and abl_seed42 is not None:
        abl_map = {
            "BC-01 Full": full_seed42["evaluation"]["full_split"]["BC-01"],
            "BC-01 Ablation": abl_seed42["evaluation"]["full_split"]["BC-01"],
        }
        for mk, lbl, fn in (
            ("rmse", "RMSE", "ablation_comparison_rmse.svg"),
            ("active_mae", "Active-MAE", "ablation_comparison_active_mae.svg"),
        ):
            p = plot_metric_comparison(
                abl_map,
                metric_key=mk,
                title=f"Ablacao (Seed 42): Full Train vs Sem i5_d_freeflight — {lbl}",
                y_label=lbl,
                out_path=plots_dir / fn,
            )
            generated_plots.append(p.name)

    # Optional inference benchmark
    benchmark_data = None
    if benchmark_json is not None and Path(benchmark_json).is_file():
        benchmark_data = json.loads(Path(benchmark_json).read_text(encoding="utf-8"))
    else:
        default_bench = Path(experiments_bc01_dir).resolve() / "inference_benchmark.json"
        if default_bench.is_file():
            benchmark_data = json.loads(default_bench.read_text(encoding="utf-8"))

    consolidated: dict[str, Any] = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "valid_runs_count": len(valid_runs),
        "full_train_runs_count": len(full_runs),
        "ablation_runs_count": len(ablation_runs),
        "excluded_non_valid_runs": [
            {
                "run_id": r["run_id"],
                "status": r["status"],
                "promotable": r["promotable"],
                "invalidation_reason": r["run_state"].get("invalidation_reason"),
                "failure_reason": r["run_state"].get("failure_reason"),
            }
            for r in non_valid_runs
        ],
        "full_train_seed_aggregation": {
            "seeds": [r["seed"] for r in sorted(full_runs, key=lambda x: int(x["seed"] or 0))],
            "per_axis": seed_agg_per_axis,
            "macro": seed_agg_macro,
        },
        "ablation_comparison": {
            "full_run_id": full_seed42["run_id"] if full_seed42 else None,
            "ablation_run_id": abl_seed42["run_id"] if abl_seed42 else None,
        },
        "runs": [
            {
                "run_id": r["run_id"],
                "regime": r["regime"],
                "seed": r["seed"],
                "status": r["status"],
                "promotable": r["promotable"],
                "best_epoch": (r["model_metrics"] or {}).get("best_epoch"),
                "best_val_loss": (r["model_metrics"] or {}).get("best_val_loss"),
                "epochs_completed": (r["model_metrics"] or {}).get("epochs_completed"),
                "total_time_s": (r["model_metrics"] or {}).get("total_time_s"),
                "peak_vram_allocated_mib": (r["model_metrics"] or {}).get("peak_vram_allocated_mib"),
                "val_macro": r["evaluation"]["full_split"]["BC-01"]["macro"],
                "val_per_axis": r["evaluation"]["full_split"]["BC-01"]["per_axis"],
                "overfitting": r["evaluation"]["diagnostics"]["overfitting"],
            }
            for r in valid_runs
        ],
        "benchmark": benchmark_data,
        "plots": generated_plots,
    }

    report_md = _render_consolidated_report_md(
        consolidated=consolidated,
        full_runs=full_runs,
        ablation_runs=ablation_runs,
        non_valid_runs=non_valid_runs,
        ref_baselines_full=ref_baselines_full,
        ref_baselines_aligned=ref_baselines_aligned,
        full_seed42=full_seed42,
        abl_seed42=abl_seed42,
        benchmark_data=benchmark_data,
    )

    (out_dir / "consolidated_summary.json").write_text(
        json.dumps(consolidated, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    md_out = out_dir / "bc01_consolidated_report.md"
    md_out.write_text(report_md, encoding="utf-8")
    txt_out = out_dir / "bc01_consolidated_report.txt"
    txt_out.write_text(report_md, encoding="utf-8")

    if export_md_path is not None:
        exp_p = Path(export_md_path).resolve()
        exp_p.parent.mkdir(parents=True, exist_ok=True)
        exp_p.write_text(report_md, encoding="utf-8")

    consolidated["report_md_path"] = str(md_out)
    consolidated["report_txt_path"] = str(txt_out)
    return consolidated


def _render_consolidated_report_md(
    *,
    consolidated: dict[str, Any],
    full_runs: list[dict[str, Any]],
    ablation_runs: list[dict[str, Any]],
    non_valid_runs: list[dict[str, Any]],
    ref_baselines_full: dict[str, Any] | None,
    ref_baselines_aligned: dict[str, Any] | None,
    full_seed42: dict[str, Any] | None,
    abl_seed42: dict[str, Any] | None,
    benchmark_data: dict[str, Any] | None,
) -> str:
    ref_run = full_runs[0] if full_runs else (ablation_runs[0] if ablation_runs else None)
    mc = (ref_run or {}).get("model_config") or {}
    tc = (ref_run or {}).get("training_config") or {}
    params_total = (mc.get("parameters") or {}).get("total")
    snap_id = ((ref_run or {}).get("run_state") or {}).get("snapshot_id")

    lines = [
        "# NeuroPilot — BC-01 CompactCNN: Relatório Consolidado de Resultados (E05-I4)",
        "",
        f"- **Gerado em (UTC):** `{consolidated['generated_at_utc']}`",
        f"- **Execuções válidas consolidadas:** `{consolidated['valid_runs_count']}` (`full_train`: `{consolidated['full_train_runs_count']}`, `no_i5_d_freeflight`: `{consolidated['ablation_runs_count']}`)",
        f"- **Snapshot oficial:** `{snap_id}`",
        f"- **Holdouts (`test`, `ood`):** bloqueados (não acessados nesta consolidação)",
        "",
        "---",
        "",
        "## 1. Arquitetura e Configuração Experimental",
        "",
        f"- **Arquitetura:** `{mc.get('architecture', 'CompactCNN')}` (5 blocos Conv2d 3x3 stride 2 + BN + SiLU + projeção 1x1 + Flatten espacial + MLP + `[sigmoid, tanh, tanh, tanh]`)",
        f"- **Parâmetros:** `{params_total:,}`" if params_total else "- **Parâmetros:** N/A (nenhuma execução válida encontrada)",
        f"- **Custo computacional:** `{mc.get('mmacs_per_sample')} MMACs` / `{mc.get('mflops_per_sample')} MFLOPs` por frame | Pesos FP32: `{mc.get('fp32_weights_mib')} MiB`",
        f"- **Otimizador / Loss / Scheduler:** `AdamW(lr={tc.get('lr')}, wd={tc.get('weight_decay')})`, `SmoothL1Loss(beta={tc.get('smooth_l1_beta')}, pesos iguais)`, `ReduceLROnPlateau(factor={tc.get('lr_factor')}, patience={tc.get('lr_patience')})`, `EarlyStopping(patience={tc.get('early_stopping_patience')})`",
        f"- **Batch / Workers / AMP:** `batch_size={tc.get('batch_size')}`, `num_workers={tc.get('num_workers')}`, `pin_memory={tc.get('pin_memory')}`, `AMP FP16={tc.get('amp')}`, `dropout={(tc.get('model') or {}).get('dropout')}`, `augmentations=[]`",
        "",
        "---",
        "",
        "## 2. Resumo das Execuções Individuais (Treino e Recursos)",
        "",
        "| Run ID | Regime | Seed | Épocas | Melhor Época | Best Val Loss | Final Train Loss | Final Val Loss | Tempo (s) | VRAM Pico Aloc. (MiB) | Macro RMSE | Macro Active-MAE |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in sorted(full_runs + ablation_runs, key=lambda x: (x["regime"], int(x["seed"] or 0), x["run_id"])):
        mm = r.get("model_metrics") or {}
        ev = r["evaluation"]["full_split"]["BC-01"]["macro"]
        lines.append(
            f"| `{r['run_id']}` | `{r['regime']}` | {r['seed']} | {mm.get('epochs_completed')} | "
            f"{mm.get('best_epoch')} | {_fmt(mm.get('best_val_loss'))} | {_fmt(mm.get('final_train_loss'))} | "
            f"{_fmt(mm.get('final_val_loss'))} | {_fmt(mm.get('total_time_s'), 1)} | "
            f"{_fmt(mm.get('peak_vram_allocated_mib'), 1)} | {_fmt(ev.get('macro_rmse'))} | {_fmt(ev.get('macro_active_mae'))} |"
        )

    if non_valid_runs:
        lines.extend([
            "",
            "### Execuções NÃO incluídas na consolidação (interrompidas, inválidas ou com falha)",
            "",
        ])
        for r in non_valid_runs:
            reason = r["run_state"].get("invalidation_reason") or r["run_state"].get("failure_reason") or "sem evaluation.json ou não concluída"
            lines.append(f"- `{r['run_id']}` — status=`{r['status']}`, promotable=`{r['promotable']}` ({reason})")

    lines.extend([
        "",
        "---",
        "",
        "## 3. Tabela Comparativa: Baselines (`BC-00`) vs `BC-01 Full Train` (Média ± DP das Sementes, Validação `N = 602`)",
        "",
    ])
    if full_runs and ref_baselines_full:
        lines.append("| Modelo | Eixo | MAE | RMSE | Bias | R² | Pearson r | Active-MAE | Active-RMSE | Neutral-MAE | Dir. Agree (Ativo) | NMAE | NRMSE |")
        lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for b_key in ("BC-00A", "BC-00B", "BC-00C"):
            for ax in TARGET_ORDER:
                a = ref_baselines_full[b_key]["per_axis"][ax]
                lines.append(
                    f"| `{b_key}` | `{ax}` | {_fmt(a['mae'])} | {_fmt(a['rmse'])} | {_fmt(a['bias'])} | "
                    f"{_fmt(a['r2'])} | {_fmt(a['pearson_r'])} | {_fmt(a['active_mae'])} | {_fmt(a['active_rmse'])} | "
                    f"{_fmt(a['neutral_mae'])} | {_fmt(a['direction_agreement_active'])} | {_fmt(a['nmae'])} | {_fmt(a['nrmse'])} |"
                )
            mc_b = ref_baselines_full[b_key]["macro"]
            lines.append(
                f"| `{b_key}` | **Macro** | **{_fmt(mc_b['macro_mae'])}** | **{_fmt(mc_b['macro_rmse'])}** | — | — | — | "
                f"**{_fmt(mc_b['macro_active_mae'])}** | **{_fmt(mc_b['macro_active_rmse'])}** | **{_fmt(mc_b['macro_neutral_mae'])}** | "
                f"**{_fmt(mc_b['macro_direction_agreement_active'])}** | **{_fmt(mc_b['macro_nmae'])}** | **{_fmt(mc_b['macro_nrmse'])}** |"
            )

        agg_ax = consolidated["full_train_seed_aggregation"]["per_axis"]
        agg_mc = consolidated["full_train_seed_aggregation"]["macro"]

        def _ms(d: dict[str, float | None]) -> str:
            if d["mean"] is None:
                return "N/A"
            return f"{d['mean']:.4f}±{d['std']:.4f}" if len(full_runs) >= 2 else f"{d['mean']:.4f}"

        for ax in TARGET_ORDER:
            a = agg_ax[ax]
            lines.append(
                f"| **`BC-01` Full** | `{ax}` | {_ms(a['mae'])} | {_ms(a['rmse'])} | {_ms(a['bias'])} | "
                f"{_ms(a['r2'])} | {_ms(a['pearson_r'])} | {_ms(a['active_mae'])} | {_ms(a['active_rmse'])} | "
                f"{_ms(a['neutral_mae'])} | {_ms(a['direction_agreement_active'])} | {_ms(a['nmae'])} | {_ms(a['nrmse'])} |"
            )
        lines.append(
            f"| **`BC-01` Full** | **Macro** | **{_ms(agg_mc['macro_mae'])}** | **{_ms(agg_mc['macro_rmse'])}** | — | — | — | "
            f"**{_ms(agg_mc['macro_active_mae'])}** | **{_ms(agg_mc['macro_active_rmse'])}** | **{_ms(agg_mc['macro_neutral_mae'])}** | "
            f"**{_ms(agg_mc['macro_direction_agreement_active'])}** | **{_ms(agg_mc['macro_nmae'])}** | **{_ms(agg_mc['macro_nrmse'])}** |"
        )
        if ref_baselines_aligned:
            pm = ref_baselines_aligned["BC-00D"]["macro"]
            lines.extend([
                "",
                f"*(Referência diagnóstica no subconjunto alinhado `N = 601`: `BC-00D` Persistence Macro MAE=`{_fmt(pm['macro_mae'])}`, RMSE=`{_fmt(pm['macro_rmse'])}`, Active-MAE=`{_fmt(pm['macro_active_mae'])}` — não é política visual executável.)*",
            ])
    else:
        lines.append("_Nenhuma execução válida de `full_train` encontrada ainda._")

    lines.extend([
        "",
        "---",
        "",
        "## 4. Comparação da Ablação (`Full Train` vs `no_i5_d_freeflight`, Seed 42)",
        "",
        "> **Nota metodológica:** a ablação mantém a normalização RGB oficial do treino completo (`official_snapshot_full_train`) para isolar o efeito dos dados de treino sem alterar o snapshot. Diferenças observadas **não** devem ser interpretadas como efeito causal das colisões em `i5_d_freeflight`.",
        "",
    ])
    if full_seed42 and abl_seed42:
        lines.append("| Eixo | Full RMSE | Ablation RMSE | Δ RMSE (Abl-Full) | Full Active-MAE | Ablation Active-MAE | Full Pearson r | Ablation Pearson r |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for ax in TARGET_ORDER:
            fa = full_seed42["evaluation"]["full_split"]["BC-01"]["per_axis"][ax]
            aa = abl_seed42["evaluation"]["full_split"]["BC-01"]["per_axis"][ax]
            d_rmse = (aa["rmse"] - fa["rmse"]) if (aa["rmse"] is not None and fa["rmse"] is not None) else None
            lines.append(
                f"| `{ax}` | {_fmt(fa['rmse'])} | {_fmt(aa['rmse'])} | {_fmt(d_rmse)} | "
                f"{_fmt(fa['active_mae'])} | {_fmt(aa['active_mae'])} | {_fmt(fa['pearson_r'])} | {_fmt(aa['pearson_r'])} |"
            )
    else:
        lines.append("_Aguardando conclusão das execuções `full_train` (seed 42) e `no_i5_d_freeflight` (seed 42)._")

    lines.extend([
        "",
        "---",
        "",
        "## 5. Diagnóstico de Overfitting e Distribuição das Previsões",
        "",
    ])
    if full_runs:
        for r in sorted(full_runs, key=lambda x: int(x["seed"] or 0)):
            ov = r["evaluation"]["diagnostics"]["overfitting"]
            space = ov.get("comparison_space", "legacy")
            comparable = ov.get("comparable", True)
            if comparable:
                tr_best = ov.get("comparable_train_loss_at_best_epoch", ov.get("train_loss_at_best_epoch"))
                va_best = ov.get("comparable_val_loss_at_best_epoch", ov.get("best_val_loss"))
                ratio_best = ov.get("comparable_val_over_train_at_best_epoch", ov.get("val_over_train_at_best_epoch"))
                tr_fin = ov.get("comparable_final_train_loss", ov.get("final_train_loss"))
                va_fin = ov.get("comparable_final_val_loss", ov.get("final_val_loss"))
                deg_fin = ov.get("comparable_val_degradation_after_best", ov.get("val_degradation_after_best"))
                lines.append(
                    f"- **Seed {r['seed']} (`{r['run_id']}`)** [`{space}`]: melhor época `{ov.get('best_epoch')}` "
                    f"(train=`{_fmt(tr_best)}`, val=`{_fmt(va_best)}`, "
                    f"ratio=`{_fmt(ratio_best, 3)}`); "
                    f"época final `{ov.get('final_epoch')}` "
                    f"(train=`{_fmt(tr_fin)}`, val=`{_fmt(va_fin)}`, "
                    f"degradação pós-best=`{_fmt(deg_fin)}`)."
                )
            else:
                lines.append(
                    f"- **Seed {r['seed']} (`{r['run_id']}`)** [`{space}` — comparabilidade indisponível]: "
                    f"melhor época `{ov.get('best_epoch')}` (val físico=`{_fmt(ov.get('best_val_loss'))}`); "
                    f"época final `{ov.get('final_epoch')}` (val físico=`{_fmt(ov.get('final_val_loss'))}`, "
                    f"degradação física pós-best=`{_fmt(ov.get('val_degradation_after_best'))}`). "
                    f"Motivo: {ov.get('unavailability_reason', 'escalas incompatíveis')}."
                )
        lines.extend([
            "",
            "### Distribuição real vs prevista e indicadores de colapso (TODAS as sementes)",
            "",
            "| Seed | Eixo | Std Ratio (pred/true) | Pred Neutro % vs Real Neutro % | Active Amp Ratio | Pred AC1 vs Real AC1 | Smooth Ratio | Flag Colapso (<0.25) |",
            "|---:|---|---:|---|---:|---|---:|---|",
        ])
        for r in sorted(full_runs, key=lambda x: int(x["seed"] or 0)):
            for ax in TARGET_ORDER:
                d = r["evaluation"]["diagnostics"]["per_axis"][ax]
                pn = f"{d['pred_neutral_frac'] * 100:.1f}%" if d["pred_neutral_frac"] is not None else "N/A"
                tn = f"{d['true_neutral_frac'] * 100:.1f}%" if d["true_neutral_frac"] is not None else "N/A"
                lines.append(
                    f"| {r['seed']} | `{ax}` | {_fmt(d['pred_to_true_std_ratio'], 3)} | {pn} vs {tn} | "
                    f"{_fmt(d['active_amplitude_ratio_pred_over_true'], 3)} | "
                    f"{_fmt(d['pred_lag1_autocorr'], 3)} vs {_fmt(d['true_lag1_autocorr'], 3)} | "
                    f"{_fmt(d['step_smoothness_ratio_pred_over_true'], 3)} | `{d['collapse_flag_low_std']}` |"
                )
    else:
        lines.append("_Aguardando execuções concluídas._")

    lines.extend([
        "",
        "---",
        "",
        "## 6. Benchmark de Inferência (`batch_size = 1`)",
        "",
    ])
    if benchmark_data:
        lines.append(format_benchmark_md(benchmark_data))
    else:
        lines.append("_Benchmark de inferência ainda não executado (`experiments/behavioral_cloning/BC-01/inference_benchmark.json` ausente)._")

    lines.extend([
        "",
        "---",
        "",
        "## 7. Limitações e Governança Científica",
        "",
        "- A partição de validação (`val`) contém uma única sessão curta (`i5_c_controlled`, 30,05 s, 602 amostras a 20 Hz, voo suave no Freestyle).",
        "- `test` (`20261214-161027`) e `ood` (`20261213-162128`) permanecem estritamente bloqueados até a E05-I7.",
        "- A CNN BC-01 opera com frame único (`T = 1`), sem observar velocidade angular ou derivada temporal entre frames.",
        "- Métricas offline favoráveis **não** comprovam que a CNN consegue pilotar o drone em loop fechado no simulador FPV.",
    ])
    return "\n".join(lines) + "\n"


__all__ = [
    "consolidate_bc01_runs",
    "discover_bc01_runs",
]
