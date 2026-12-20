#!/usr/bin/env python3
"""Reprocess BC overfitting diagnostics and learning-curve plots under Revision v2.1.

Reads existing `training_history.csv`, `evaluation.json`, and `training_config.json`
without modifying ANY original historical artifact, checkpoint, or prediction file.
Writes side-by-side Revision v2.1 reports and plots under:
`experiments/behavioral_cloning/BC-01/overfitting_revision_v2_1/`.
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neuropilot.bc.evaluation.bc01_eval import _load_history_csv
from neuropilot.bc.evaluation.diagnostics import compute_overfitting_diagnostics
from neuropilot.bc.evaluation.plots import plot_learning_curves, plot_loss_by_axis

EXPERIMENTS_ROOT = ROOT / "experiments" / "behavioral_cloning"
MODELS_ROOT = ROOT / "models" / "behavioral_cloning"
OUT_DIR = EXPERIMENTS_ROOT / "BC-01" / "overfitting_revision_v2_1"

PLOT_RUN_IDS = frozenset({
    "bc01_v3_full_seed42",
    "bc01_v4a_activity_seed42",
    "bc01_v4b_axis_seed42",
    "bc01_v4c_combined_seed42",
    "bc01_v5a_scale_seed42",
    "bc01_v5b_tanh_seed42",
})


def _fmt(val: float | None, digits: int = 4) -> str:
    return "N/A" if val is None else f"{val:.{digits}f}"


def main() -> None:
    plots_dir = OUT_DIR / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    entries: list[dict[str, Any]] = []
    for exp_dir in sorted(EXPERIMENTS_ROOT.iterdir(), key=lambda p: p.name):
        if not exp_dir.is_dir() or not exp_dir.name.startswith("BC-"):
            continue
        exp_id = exp_dir.name
        for run_dir in sorted(exp_dir.iterdir(), key=lambda p: p.name):
            hist_path = run_dir / "training_history.csv"
            eval_path = run_dir / "evaluation.json"
            if not (run_dir.is_dir() and hist_path.is_file() and eval_path.is_file()):
                continue
            run_id = run_dir.name
            history = _load_history_csv(hist_path)
            eval_data = json.loads(eval_path.read_text(encoding="utf-8"))
            tcfg_path = MODELS_ROOT / exp_id / run_id / "training_config.json"
            tcfg = json.loads(tcfg_path.read_text(encoding="utf-8")) if tcfg_path.is_file() else {}
            model_cfg = tcfg.get("model") or {}
            raw_aw = tcfg.get("axis_weights", [1.0, 1.0, 1.0, 1.0])
            aw_vals = list(raw_aw.values()) if isinstance(raw_aw, dict) else list(raw_aw)
            is_weighted = bool(
                abs(float(tcfg.get("active_weight", 1.0)) - 1.0) > 1e-9
                or abs(float(tcfg.get("neutral_weight", 1.0)) - 1.0) > 1e-9
                or any(abs(float(v) - 1.0) > 1e-9 for v in aw_vals)
            )
            action_rep = model_cfg.get("action_representation", "physical_sigmoid")

            legacy_ov = (eval_data.get("diagnostics") or {}).get("overfitting") or {}
            revised_ov = compute_overfitting_diagnostics(
                history,
                is_weighted_loss=is_weighted,
                action_representation=action_rep,
            )

            affected_by_high1 = is_weighted or (action_rep != "physical_sigmoid")
            generated_plots: list[str] = []
            if run_id in PLOT_RUN_IDS:
                lc_p = plot_learning_curves(
                    history,
                    plots_dir / f"{run_id}_learning_curves_v2_1.svg",
                    title=f"{exp_id} / {run_id} — Curvas de Aprendizado",
                )
                ax_p = plot_loss_by_axis(
                    history,
                    plots_dir / f"{run_id}_loss_by_axis_v2_1.svg",
                    title=f"{exp_id} / {run_id} — Loss por Eixo",
                )
                generated_plots = [
                    lc_p.relative_to(ROOT).as_posix(),
                    ax_p.relative_to(ROOT).as_posix(),
                ]

            entries.append({
                "experiment_id": exp_id,
                "run_id": run_id,
                "is_weighted_loss": is_weighted,
                "action_representation": action_rep,
                "affected_by_high1": affected_by_high1,
                "source_history_relpath": hist_path.relative_to(ROOT).as_posix(),
                "historical_legacy_overfitting": {
                    "best_epoch": legacy_ov.get("best_epoch"),
                    "train_loss_at_best_epoch": legacy_ov.get("train_loss_at_best_epoch"),
                    "best_val_loss": legacy_ov.get("best_val_loss"),
                    "val_over_train_at_best_epoch": legacy_ov.get("val_over_train_at_best_epoch"),
                    "final_epoch": legacy_ov.get("final_epoch"),
                    "final_train_loss": legacy_ov.get("final_train_loss"),
                    "final_val_loss": legacy_ov.get("final_val_loss"),
                    "val_over_train_at_final_epoch": legacy_ov.get("val_over_train_at_final_epoch"),
                },
                "revised_v2_1_overfitting": revised_ov,
                "plots_v2_1": generated_plots,
            })

    payload = {
        "diagnostics_revision": "2.1",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "methodological_note": (
            "Reprocessamento nao destrutivo dos diagnosticos de overfitting (Revisao v2.1, resolucao de HIGH-1). "
            "Todos os artefatos historicos originais (evaluation.json, report.md, learning_curves.svg, "
            "loss_by_axis.svg, predictions.parquet e checkpoints .pt) foram preservados intactos. "
            "Nenhum treinamento foi repetido."
        ),
        "total_runs_reprocessed": len(entries),
        "affected_runs_count": sum(1 for e in entries if e["affected_by_high1"]),
        "runs": entries,
    }

    json_path = OUT_DIR / "overfitting_diagnostics_v2_1.json"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    md_lines = [
        "# Revisão Metodológica `v2.1` — Diagnóstico de Overfitting (Resolução de `HIGH-1`)",
        "",
        "> **Nota de preservação histórica:** este relatório foi gerado de forma não destrutiva exclusivamente a partir dos arquivos `training_history.csv` e `evaluation.json` existentes. Todos os artefatos históricos originais (`evaluation.json`, `report.md`, `predictions.parquet`, gráficos originais e checkpoints `.pt`) foram mantidos intactos e nenhum treinamento foi repetido.",
        "",
        "## 1. Natureza da Correção (`HIGH-1`)",
        "",
        "Na implementação original (`v1`/`v2.0`), `diagnostics.py` calculava razões e diferenças entre `val_loss` (sempre SmoothL1 físico não ponderado) e `train_loss` (SmoothL1 ponderado nas variantes V4; SmoothL1 normalizado com `throttle` em `[-1, 1]` nas variantes V5). Isso produzia razões em escalas incompatíveis — em especial subestimando o overfitting da `V5-B` (`1.4382` reportado vs `2.0485` real no espaço normalizado na melhor época, e `3.9415` vs `5.3612` na época final) e mascarando o regime real das variantes V4.",
        "",
        "Na **Revisão `v2.1`**:",
        "- **V1 / V2.1 / V3 / BC-02..BC-05 (convencionais):** comparam `train_loss` e `val_loss` no espaço físico não ponderado (`physical_unweighted`).",
        "- **V4-A / V4-B / V4-C (ponderadas):** comparam `train_unweighted_loss` vs `val_unweighted_loss` no espaço físico não ponderado (`physical_unweighted`) e reportam separadamente o espaço ponderado de otimização (`train_weighted_loss` vs `val_weighted_loss`).",
        "- **V5-A / V5-B (normalizadas):** comparam `train_loss` vs `val_normalized_loss` no espaço normalizado equivalente (`normalized_optimization_space`) e reportam separadamente `val_loss` físico (critério oficial de seleção `best.pt`), sem misturar escalas.",
        "",
        "## 2. Execuções Afetadas (`V4-A/B/C`, `V5-A/B`) vs Controle (`V3 seed 42`)",
        "",
        "| Run ID | Espaço `v2.1` | Melhor Época | Ratio Legado (Best) | **Ratio Corrigido `v2.1` (Best)** | Época Final | Ratio Legado (Final) | **Ratio Corrigido `v2.1` (Final)** | Δ Val Física pós-best |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]

    focus_ids = [
        "bc01_v3_full_seed42",
        "bc01_v4a_activity_seed42",
        "bc01_v4b_axis_seed42",
        "bc01_v4c_combined_seed42",
        "bc01_v5a_scale_seed42",
        "bc01_v5b_tanh_seed42",
    ]
    by_id = {e["run_id"]: e for e in entries}
    for rid in focus_ids:
        if rid not in by_id:
            continue
        e = by_id[rid]
        leg = e["historical_legacy_overfitting"]
        rev = e["revised_v2_1_overfitting"]
        md_lines.append(
            f"| `{rid}` | `{rev['comparison_space']}` | {rev['best_epoch']} | "
            f"{_fmt(leg.get('val_over_train_at_best_epoch'), 4)} | **{_fmt(rev.get('val_over_train_at_best_epoch'), 4)}** | "
            f"{rev['final_epoch']} | {_fmt(leg.get('val_over_train_at_final_epoch'), 4)} | "
            f"**{_fmt(rev.get('val_over_train_at_final_epoch'), 4)}** | "
            f"{_fmt(rev.get('val_degradation_after_best'), 6)} |"
        )

    md_lines.extend([
        "",
        "### Espaço Separado de Otimização (V4 Ponderado e V5 Normalizado)",
        "",
        "| Run ID | Espaço de Otimização | Train @ Best | Val @ Best | Ratio @ Best | Train @ Final | Val @ Final | Ratio @ Final | Δ Val Otim. pós-best |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for rid in focus_ids:
        if rid not in by_id:
            continue
        opt = by_id[rid]["revised_v2_1_overfitting"].get("optimization_space")
        if not opt:
            continue
        md_lines.append(
            f"| `{rid}` | `{opt['space']}` | {_fmt(opt['train_at_best_epoch'], 6)} | "
            f"{_fmt(opt['val_at_best_epoch'], 6)} | {_fmt(opt['val_over_train_at_best_epoch'], 4)} | "
            f"{_fmt(opt['train_at_final_epoch'], 6)} | {_fmt(opt['val_at_final_epoch'], 6)} | "
            f"{_fmt(opt['val_over_train_at_final_epoch'], 4)} | {_fmt(opt['val_degradation_after_best'], 6)} |"
        )

    md_lines.extend([
        "",
        "## 3. Panorama Completo de Todas as Execuções Reprocessadas (`N = " + str(len(entries)) + "`)",
        "",
        "| Exp | Run ID | Afetada `HIGH-1` | Espaço `v2.1` | Best Ep | Train Comp. (Best) | Val Comp. (Best) | Ratio `v2.1` (Best) | Final Ep | Ratio `v2.1` (Final) | Val Física (Best) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ])
    for e in entries:
        rev = e["revised_v2_1_overfitting"]
        phys = rev.get("physical_validation") or {}
        md_lines.append(
            f"| `{e['experiment_id']}` | `{e['run_id']}` | `{'sim' if e['affected_by_high1'] else 'nao'}` | "
            f"`{rev.get('comparison_space')}` | {rev.get('best_epoch')} | "
            f"{_fmt(rev.get('comparable_train_loss_at_best_epoch'), 6)} | "
            f"{_fmt(rev.get('comparable_val_loss_at_best_epoch'), 6)} | "
            f"{_fmt(rev.get('val_over_train_at_best_epoch'), 4)} | "
            f"{rev.get('final_epoch')} | {_fmt(rev.get('val_over_train_at_final_epoch'), 4)} | "
            f"{_fmt(phys.get('best_val_loss'), 6)} |"
        )

    md_lines.extend([
        "",
        "## 4. Gráficos Reprocessados (Escalas Separadas, Rev. `v2.1`)",
        "",
        "Os gráficos abaixo foram regenerados em `experiments/behavioral_cloning/BC-01/overfitting_revision_v2_1/plots/` preservando os SVGs históricos originais:",
        "",
    ])
    for rid in focus_ids:
        if rid in by_id:
            for relp in by_id[rid]["plots_v2_1"]:
                md_lines.append(f"- `{relp}`")

    md_path = OUT_DIR / "overfitting_diagnostics_v2_1.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[OK] Reprocessed {len(entries)} runs ({payload['affected_runs_count']} affected by HIGH-1).")
    print(f"[OK] Wrote {json_path.relative_to(ROOT)} and {md_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
