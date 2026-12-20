#!/usr/bin/env python3
"""Compare official best checkpoints on the frozen historical and independent populations."""
import argparse
import csv
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from neuropilot.bc.action_representation import V3_DIGEST
from neuropilot.bc.config import TARGET_ORDER
from neuropilot.bc.dataset import BCDataset
from neuropilot.bc.evaluation.architecture_comparison import _evaluate_run_on_target_keys, _load_predictions_parquet
from neuropilot.bc.evaluation.bc01_eval import _load_history_csv, verify_predictions_parquet_integrity
from neuropilot.bc.evaluation.compare_bc01_v4 import V4_VARIANTS, _plot_v4_unweighted_val_curves
from neuropilot.bc.evaluation.complementary_eval import _load_verified_complementary_session, predict_complementary_frames
from neuropilot.bc.evaluation.plots import plot_metric_comparison, plot_real_vs_pred_axis
from neuropilot.bc.snapshot import load_and_verify_snapshot
from neuropilot.bc.training.trainer import load_model_from_checkpoint, resolve_device, sha256_file
from neuropilot.bc.transforms import RGBNormalizer

RUNS = {s["key"]: s["run_id"] for s in V4_VARIANTS}
RUNS.update({"V5-A": "bc01_v5a_scale_seed42", "V5-B": "bc01_v5b_tanh_seed42"})
SESSIONS = {
    "val_takeoff_landing_01": "aa8d4dcb56697a53d54e1e077cb7afeb5ba21b60e7cb7a3174a911e0762833d4",
    "val_obstacles_01": "260b2f4ee97d6edcd8a4536f5ade9f331d2b15000ced91492c48ac6f060558d7",
}
SNAP = ROOT / "data/bc_snapshots/bc01_freestyle_first_v3_20hz_224x126_98a1269bd5b2"
EXPERIMENTS = ROOT / "experiments/behavioral_cloning/BC-01"
MODELS = ROOT / "models/behavioral_cloning/BC-01"


def _log(msg: str, t0: float | None = None) -> None:
    prefix = f"[compare_bc01_v5 +{time.monotonic() - t0:6.1f}s]" if t0 is not None else "[compare_bc01_v5]"
    print(f"{prefix} {msg}", flush=True)


def summarize(data, keys, truth, plots, variant, population):
    scores = _evaluate_run_on_target_keys(data, keys, truth)
    pred = scores.pop("y_pred")
    prefix = f"{population}_{variant}"
    bins = np.linspace(0., 1., 21)
    counts = [np.histogram(a[:, 0], bins)[0] for a in (truth, pred)]
    lines = ['<svg xmlns="http://www.w3.org/2000/svg" width="720" height="270">',
             f'<text x="25" y="24">{prefix} | Throttle — azul: humano, laranja: modelo</text>']
    scale = 170 / max(c.max() for c in counts)
    for i in range(20):
        for j, color in enumerate(("#2563eb", "#d97706")):
            height = counts[j][i] * scale
            lines.append(f'<rect x="{45+i*31+j*13}" y="{215-height}" width="13" height="{height}" fill="{color}"/>')
    lines.extend([f'<text x="45" y="248">0</text><text x="650" y="248">1</text>',
                  f'<text x="5" y="50">{max(c.max() for c in counts)}</text></svg>'])
    (plots / f"{prefix}_distribution.svg").write_text("\n".join(lines))
    segment_ids = np.array([key[1] for key in keys])
    times = np.array([key[3] for key in keys])
    for seg in np.unique(segment_ids):
        mask = segment_ids == seg
        seconds = (times[mask] - times[mask][0]) / 1e9
        plot_real_vs_pred_axis(seconds, truth[mask, 0], pred[mask, 0], axis="throttle",
                               title=f"{prefix} | segmento {seg}", out_path=plots/f"{prefix}_seg{seg}.svg")
    middle = (truth[:, 0] >= .25) & (truth[:, 0] <= .75)
    scores["intermediate_throttle"] = dict(n=int(middle.sum()), mae=float(np.abs(
        truth[middle, 0]-pred[middle, 0]).mean()) if middle.any() else None)
    return scores


def compare(output, device, allow_pending):
    t0 = time.monotonic()
    _log(f"Iniciando comparacao BC-01 V3/V4/V5 (device={device}, output={output})", t0)
    source = ROOT / "data/sessions"
    _log("Verificando integridade do snapshot congelado V3 e elegibilidade das sessoes...", t0)
    manifest = load_and_verify_snapshot(SNAP, sessions_root=source)
    if manifest["manifest_digest"] != V3_DIGEST or set(SESSIONS).intersection(s["session_id"] for s in manifest["sessions"]):
        raise ValueError("Incorrect snapshot or complementary session present in frozen split")
    _log(f"Snapshot V3 verificado com sucesso (digest={manifest['manifest_digest'][:16]}...).", t0)
    refs = {}
    for seq, n in ((1, 602), (8, 595)):
        ds = BCDataset(SNAP, split="val", sequence_length=seq, normalize=False, manifest=manifest)
        if len(ds) != n:
            raise ValueError("Unexpected historical population")
        meta = [ds.get_sample_metadata(i) for i in range(n)]
        keys = [(r["session_id"], r["segment_id"], r["frame_id"], r["capture_ns"]) for r in meta]
        refs[f"i5_c_controlled_{n}"] = (keys, np.array([[r[a] for a in TARGET_ORDER] for r in meta]))

    available = {}
    eval_reports = {}
    _log(f"Verificando integridade dos checkpoints oficiais ({len(RUNS)} variantes)...", t0)
    for variant, run in RUNS.items():
        checkpoint = MODELS / run / "best.pt"
        if not checkpoint.exists() and allow_pending and variant.startswith("V5"):
            _log(f"  [PENDENTE] {variant} ({run}): checkpoint ausente (permitido por --allow-pending-v5)", t0)
            continue
        state = json.loads((EXPERIMENTS/run/"run_state.json").read_text())
        report = json.loads((EXPERIMENTS/run/"evaluation.json").read_text())
        digest = sha256_file(checkpoint)
        if (state["status"] != "completed" or not state["promotable"] or
                report["checkpoint_sha256"] != digest or state["checkpoints"]["best.pt"]["sha256"] != digest
                or report["snapshot_manifest_digest"] != V3_DIGEST or report["eval_split"] != "val"):
            raise ValueError(f"Historical evaluation does not match official best.pt for {run}")
        available[variant] = checkpoint
        eval_reports[variant] = report
        _log(f"  [OK] {variant} ({run}): best.pt sha256={digest[:12]}...", t0)
    plots = output / "plots"
    plots.mkdir(exist_ok=True, parents=True)
    snapshot_origins = {record.get("original_mp4_sha256") for record in manifest["sessions"]}
    if snapshot_origins.intersection(SESSIONS.values()):
        raise ValueError("Complementary recording shares an origin with the frozen snapshot")
    _log(f"Carregando e verificando {len(SESSIONS)} sessoes complementares independentes...", t0)
    sessions = []
    for idx_s, (sid, sha) in enumerate(SESSIONS.items(), start=1):
        _log(f"  Sessao [{idx_s}/{len(SESSIONS)}]: {sid}...", t0)
        sess_data = _load_verified_complementary_session(source / sid, expected_capture_sha256=sha)
        sessions.append(sess_data)
        _log(f"  [OK] {sid}: {sess_data['eligible_frames']} frames elegiveis verificados.", t0)

    results, histories, provenance = {}, {}, {}
    total_variants = len(available)
    for idx_v, (variant, checkpoint) in enumerate(available.items(), start=1):
        run = RUNS[variant]
        _log(f"Avaliando checkpoint [{idx_v}/{total_variants}] {variant} ({run})...", t0)
        pred_path = EXPERIMENTS / run / "predictions.parquet"
        pred_integrity = verify_predictions_parquet_integrity(pred_path, eval_reports[variant])
        _log(f"  Integridade de predictions.parquet ({variant}): {pred_integrity['status']}", t0)
        historical = _load_predictions_parquet(pred_path)
        if len(set(historical["keys"])) != 602 or len(historical["keys"]) != 602:
            raise ValueError(f"Invalid validation prediction keys for {run}")
        model, ckpt = load_model_from_checkpoint(checkpoint, device=device)
        if ckpt["run_id"] != run or ckpt["snapshot_manifest_digest"] != V3_DIGEST or ckpt["seed"] != 42:
            raise ValueError(f"Unexpected checkpoint identity for {run}")
        rgb = RGBNormalizer.from_dict(ckpt["normalization"])
        provenance[variant] = dict(
            run_id=run,
            checkpoint_sha256=sha256_file(checkpoint),
            predictions_integrity=pred_integrity,
            rgb=rgb.to_dict(),
            best_epoch=ckpt["epoch"],
        )
        histories[variant] = _load_history_csv(EXPERIMENTS/run/"training_history.csv")
        best_row = next(row for row in histories[variant] if row["epoch"] == ckpt["epoch"])
        last_row = histories[variant][-1]
        provenance[variant]["best_to_last"] = {
            "epochs": last_row["epoch"] - best_row["epoch"],
            "physical_val_loss_change": last_row["val_loss"] - best_row["val_loss"],
            "within_variant_train_loss_change": last_row["train_loss"] - best_row["train_loss"],
        }
        for pop, (keys, truth) in refs.items():
            _log(f"  [{variant}] Processando populacao historica {pop} (N={len(keys)})...", t0)
            results.setdefault(pop, {})[variant] = summarize(historical, keys, truth, plots, variant, pop)
        complementary = []
        for idx_s, session in enumerate(sessions, start=1):
            sid = session["session_id"]
            truth = session["targets"]
            _log(f"  [{variant}] Inferencia na sessao complementar [{idx_s}/{len(sessions)}] {sid} (N={len(truth)})...", t0)
            pred = predict_complementary_frames(model, rgb, session["frames_rgb_uint8"], device, 64)
            sids = [sid] * len(truth)
            keys = list(zip(sids, session["segment_ids"], session["frame_ids"], session["capture_ns"]))
            data = dict(session_ids=sids, maps=["unknown"] * len(truth), keys=keys, y_true=truth, y_pred=pred,
                        segment_ids=session["segment_ids"], frame_ids=session["frame_ids"], capture_ns=session["capture_ns"])
            results.setdefault(sid, {})[variant] = summarize(data, keys, truth, plots, variant, sid)
            complementary.append(data)
        # Pool raw samples, preserving session/segment keys for transitions and episodes.
        pooled = {
            field: [item for session_data in complementary for item in session_data[field]]
            for field in ("session_ids", "maps", "keys", "segment_ids", "frame_ids", "capture_ns")
        }
        for field in ("y_true", "y_pred"):
            pooled[field] = np.concatenate([session_data[field] for session_data in complementary])
        combined = _evaluate_run_on_target_keys(pooled, pooled["keys"], pooled["y_true"])
        combined.pop("y_pred")
        results.setdefault("complementares_global", {})[variant] = combined
        _log(f"  [CONCLUIDO] {variant} ({idx_v}/{total_variants})", t0)
    _log("Gerando graficos comparativos e tabelas consolidadas...", t0)
    _plot_v4_unweighted_val_curves(histories, plots/"validation.svg", title="BC-01 | SmoothL1 de validação na escala física")
    rows = []
    for pop, variants in results.items():
        for section, metric in (("regression","mae"), ("regression","rmse"), ("regression","active_mae"),
                                ("activity_metrics","active_f1"), ("event_metrics","event_f1"),
                                ("diagnostics","pred_to_true_std_ratio"), ("activity_metrics","false_activation_rate")):
            plot_metric_comparison({v:r[section] for v,r in variants.items()}, metric_key=metric,
                                   title=f"{pop} | {metric}", y_label=metric, out_path=plots/f"{pop}_{metric}.svg")
        for variant, report in variants.items():
            for axis in TARGET_ORDER:
                act = report["activity_metrics"]["per_axis"][axis]
                evt = report["event_metrics"]["per_axis"][axis]
                diag = report["diagnostics"]["per_axis"][axis]
                rows.append(dict(population=pop, variant=variant, axis=axis,
                                 **{k:v for k,v in report["regression"]["per_axis"][axis].items() if k!="axis"},
                                 **{k:act[k] for k in ("active_precision","active_recall","active_f1","false_activation_rate")},
                                 direction_accuracy=act["direction_and_intensity"]["direction_accuracy_on_true_active"],
                                 event_f1=evt["event_f1"], onset_delay_ms=evt["onset_delay_ms"]["mean"],
                                 std_ratio=diag["pred_to_true_std_ratio"], collapse=diag["collapse_flag_low_std"]))
    csv_path = output / "metrics_by_axis.csv"
    json_path = output / "comparison.json"
    md_path = output / "comparison.md"
    with csv_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    payload = dict(snapshot_digest=V3_DIGEST, checkpoints=provenance, pending=sorted(RUNS.keys()-available.keys()),
                   complementary_sessions={
                       s["session_id"]: {k: s[k] for k in ("original_mp4_sha256", "semantic_digest", "eligible_frames")}
                       for s in sessions
                   }, populations=results)
    json_path.write_text(json.dumps(payload, indent=2, allow_nan=False)+"\n")
    lines = ["# BC-01 V5 — avaliação física, seed 42", "", "Pendentes: " + (", ".join(payload["pending"]) or "nenhuma"),
             "", "| População | Variante | N | Macro MAE | Macro RMSE | Active F1 | Event F1 |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for pop, variants in results.items():
        for variant, r in variants.items():
            macro = r["regression"]["macro"]
            scores = [macro["macro_mae"], macro["macro_rmse"], r["activity_metrics"]["macro"]["macro_active_f1"],
                      r["event_metrics"]["macro"]["macro_event_f1"]]
            lines.append(f"| {pop} | {variant} | {r['n_samples']} | "+" | ".join(
                "—" if x is None else f"{x:.4f}" for x in scores)+" |")
    lines.extend(["", "## Throttle por sessão", "",
                  "| População | Variante | MAE intermediário | Acerto de direção nas subidas | Acerto nas descidas | Saturação baixa / alta (fração prevista) |",
                  "|---|---|---:|---:|---:|---|"])
    for pop, variants in results.items():
        for variant, report in variants.items():
            if "intermediate_throttle" not in report:
                continue
            transitions = report["activity_metrics"]["throttle_power_analysis"]["transitions"]
            diagnostic = report["diagnostics"]["per_axis"]["throttle"]
            values = (report["intermediate_throttle"]["mae"], transitions["rising"]["delta_direction_accuracy"],
                      transitions["falling"]["delta_direction_accuracy"])
            formatted = ["—" if v is None else f"{v:.4f}" for v in values]
            saturation = [diagnostic[f"saturation_pred_{side}_frac"] for side in ("low", "high")]
            lines.append(f"| {pop} | {variant} | " + " | ".join(formatted) + f" | {saturation[0]:.4f} / {saturation[1]:.4f} |")
    lines.extend(["", "## Evolução após a época selecionada", "",
                  "| Variante | Melhor época | Épocas adicionais | Δ loss física de validação | Δ loss de treino na própria variante |",
                  "|---|---:|---:|---:|---:|"])
    for variant, entry in provenance.items():
        change = entry["best_to_last"]
        lines.append(f"| {variant} | {entry['best_epoch']} | {change['epochs']} | "
                     f"{change['physical_val_loss_change']:+.5f} | {change['within_variant_train_loss_change']:+.5f} |")
    md_path.write_text("\n".join(lines)+"\n")
    _log(
        f"Comparacao finalizada com sucesso (variantes={len(available)}, pendentes={len(payload['pending'])}). "
        f"Relatorios gerados: {md_path}, {json_path}, {csv_path}, plots={plots}",
        t0,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=EXPERIMENTS/"comparison_v3_vs_v5")
    parser.add_argument("--device", choices=("cuda", "cpu", "auto"), default="auto")
    parser.add_argument("--allow-pending-v5", action="store_true", help="Report existing controls before manual V5 training")
    args = parser.parse_args()
    compare(args.output_dir, resolve_device(args.device), args.allow_pending_v5)
