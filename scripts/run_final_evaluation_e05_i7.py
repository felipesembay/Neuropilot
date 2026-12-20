#!/usr/bin/env python3
"""E05-I7 — One-shot Protected Final Evaluation on frozen V3 `test` and `ood` holdouts.

Strict governance:
- Refuses to access protected splits (`test`, `ood`) unless `--authorize-protected-holdout-eval`
  is explicitly passed on the CLI. Does NOT modify default holdout protections anywhere in `src/`.
- Reads and verifies `protocol_frozen.json` (candidate checkpoints, SHA-256s, configs, RGB
  normalizations) and verifies the frozen V3 snapshot inside `verified_snapshot_guard()`.
- Loads every candidate exclusively via `load_model_from_checkpoint()`, asserts the public
  physical inference contract (`model(x)` -> throttle [0,1], yaw/pitch/roll [-1,1]; zero
  external throttle decode), and evaluates `test` (Freestyle) and `ood` (Warehouse) strictly
  separately using audited v2.0 metrics.
"""

from __future__ import annotations

import argparse
import csv
from html import escape
import json
from pathlib import Path
import sys
import time
from typing import Any, Mapping, Sequence

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from neuropilot.bc.config import TARGET_ORDER
from neuropilot.bc.dataloader import build_dataloader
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
from neuropilot.bc.evaluation.bc01_eval import _load_train_targets_for_baselines
from neuropilot.bc.evaluation.diagnostics import compute_prediction_diagnostics
from neuropilot.bc.evaluation.event_metrics import EVENT_METRICS_VERSION, evaluate_temporal_events
from neuropilot.bc.evaluation.metrics import enforce_split_access, evaluate_predictions
from neuropilot.bc.evaluation.plots import plot_metric_comparison
from neuropilot.bc.snapshot import verified_snapshot_guard
from neuropilot.bc.training.trainer import (
    collect_hardware_info,
    get_checkpoint_inference_contract,
    load_model_from_checkpoint,
    resolve_device,
    sha256_file,
)
from neuropilot.bc.transforms import RGBNormalizer

DEFAULT_OUT_DIR = ROOT / "experiments" / "behavioral_cloning" / "final_evaluation_e05_i7"
DEFAULT_PROTOCOL = DEFAULT_OUT_DIR / "protocol_frozen.json"
DEFAULT_SESSIONS_ROOT = ROOT / "data" / "sessions"


def _log(msg: str, t0: float) -> None:
    print(f"[E05-I7 +{time.monotonic() - t0:6.1f}s] {msg}", flush=True)


def _write_csv(path: Path, fieldnames: Sequence[str], rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r.get(k) for k in fieldnames})


def _save_predictions_parquet(
    out_path: Path,
    meta_rows: Sequence[Mapping[str, Any]],
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, Any]:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    table_dict: dict[str, Any] = {
        "session_id": [str(m["session_id"]) for m in meta_rows],
        "map": [str(m["map"]) for m in meta_rows],
        "segment_id": [int(m["segment_id"]) for m in meta_rows],
        "frame_id": [int(m["frame_id"]) for m in meta_rows],
        "capture_ns": [int(m["capture_ns"]) for m in meta_rows],
    }
    for i, ax in enumerate(TARGET_ORDER):
        table_dict[f"true_{ax}"] = y_true[:, i].astype(np.float64)
        table_dict[f"pred_{ax}"] = y_pred[:, i].astype(np.float64)
        table_dict[f"err_{ax}"] = (y_pred[:, i] - y_true[:, i]).astype(np.float64)
    pq.write_table(pa.table(table_dict), out_path)
    return {
        "relpath": out_path.relative_to(ROOT).as_posix() if out_path.is_relative_to(ROOT) else str(out_path),
        "bytes": int(out_path.stat().st_size),
        "sha256": sha256_file(out_path),
        "n_rows": int(len(meta_rows)),
    }


def _compute_intermediate_throttle(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    t_true = y_true[:, 0]
    t_pred = y_pred[:, 0]
    mask = (t_true >= 0.25) & (t_true <= 0.75)
    n = int(np.sum(mask))
    if n == 0:
        return {
            "range": [0.25, 0.75],
            "n_samples": 0,
            "frac_samples": 0.0,
            "mae": None,
            "rmse": None,
            "bias": None,
            "true_mean": None,
            "pred_mean": None,
            "pred_std": None,
            "pred_in_range_frac": None,
            "pred_high_sat_on_intermediate_frac": None,
        }
    err = t_pred[mask] - t_true[mask]
    return {
        "range": [0.25, 0.75],
        "n_samples": n,
        "frac_samples": float(n / max(len(t_true), 1)),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err * err))),
        "bias": float(np.mean(err)),
        "true_mean": float(np.mean(t_true[mask])),
        "pred_mean": float(np.mean(t_pred[mask])),
        "pred_std": float(np.std(t_pred[mask])),
        "pred_in_range_frac": float(np.mean((t_pred[mask] >= 0.25) & (t_pred[mask] <= 0.75))),
        "pred_high_sat_on_intermediate_frac": float(np.mean(t_pred[mask] >= 0.95)),
    }


def _evaluate_predictions_bundle(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    meta_rows: Sequence[Mapping[str, Any]],
    *,
    nominal_dt_ms: float = 50.0,
) -> dict[str, Any]:
    sids = [str(m["session_id"]) for m in meta_rows]
    maps = [str(m["map"]) for m in meta_rows]
    segs = [int(m["segment_id"]) for m in meta_rows]
    fids = [int(m["frame_id"]) for m in meta_rows]
    caps = [int(m["capture_ns"]) for m in meta_rows]

    reg = evaluate_predictions(y_true, y_pred, session_ids=sids, maps=maps)
    diag = compute_prediction_diagnostics(
        y_true,
        y_pred,
        session_ids=sids,
        segment_ids=segs,
        frame_ids=fids,
        capture_ns=caps,
        top_k_errors=10,
    )
    act = compute_activity_and_natural_piloting_metrics(
        y_true,
        y_pred,
        session_ids=sids,
        segment_ids=segs,
        capture_ns=caps,
        nominal_dt_ms=nominal_dt_ms,
    )
    evt = evaluate_temporal_events(
        y_true,
        y_pred,
        session_ids=sids,
        segment_ids=segs,
        capture_ns=caps,
        nominal_dt_ms=nominal_dt_ms,
    )
    inter_thr = _compute_intermediate_throttle(y_true, y_pred)
    return {
        "n_samples": int(len(y_true)),
        "regression": reg,
        "diagnostics": diag,
        "activity_metrics": act,
        "event_metrics": evt,
        "intermediate_throttle": inter_thr,
    }


def _predict_model_on_dataset(
    model: torch.nn.Module,
    dataset: BCDataset,
    device: torch.device,
    *,
    batch_size: int = 64,
) -> np.ndarray:
    loader = build_dataloader(
        dataset,
        batch_size=batch_size,
        num_workers=0,
        pin_memory=False,
        seed=42,
        shuffle=False,
        drop_last=False,
    )
    preds_list: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            imgs = batch["image"].to(device, dtype=torch.float32)
            out = model(imgs)
            if not torch.isfinite(out).all():
                raise ValueError("Non-finite prediction returned by model(x) during protected evaluation.")
            out_np = out.detach().cpu().float().numpy().astype(np.float64)
            # Enforce physical output contract bounds strictly (MEDIUM-1)
            if np.any(out_np[:, 0] < -1e-6) or np.any(out_np[:, 0] > 1.0 + 1e-6):
                raise ValueError(
                    f"Throttle output out of physical [0, 1] bounds: min={out_np[:, 0].min()}, max={out_np[:, 0].max()}"
                )
            if np.any(out_np[:, 1:] < -1.0 - 1e-6) or np.any(out_np[:, 1:] > 1.0 + 1e-6):
                raise ValueError(
                    f"Angular output out of physical [-1, 1] bounds: min={out_np[:, 1:].min()}, max={out_np[:, 1:].max()}"
                )
            preds_list.append(out_np)
    return np.vstack(preds_list)


def _plot_throttle_distributions_panel(
    y_true: np.ndarray,
    preds_by_model: Mapping[str, np.ndarray],
    out_path: Path,
    title: str,
) -> Path:
    """Render side-by-side 20-bin throttle histograms (human vs each neural model)."""
    models = list(preds_by_model.keys())
    cols = 3
    rows = (len(models) + cols - 1) // cols
    w, h = 960, 72 + rows * 225
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        'style="background:#ffffff;font-family:sans-serif;">',
        f'<text x="{w / 2:.1f}" y="28" text-anchor="middle" font-size="16" font-weight="bold" fill="#111827">{escape(title)}</text>',
        f'<text x="{w / 2:.1f}" y="48" text-anchor="middle" font-size="11" fill="#475569">Azul: piloto humano (ground truth) | Laranja: modelo | Faixa fisica [0.0, 1.0]</text>',
    ]
    bins = np.linspace(0.0, 1.0, 21)
    true_hist = np.histogram(y_true[:, 0], bins=bins)[0].astype(np.float64)
    true_frac = true_hist / max(true_hist.sum(), 1.0)

    pw, ph = 265, 145
    for idx, mkey in enumerate(models):
        r_i, c_i = divmod(idx, cols)
        x0 = 42 + c_i * 310
        y0 = 78 + r_i * 220
        pred_hist = np.histogram(preds_by_model[mkey][:, 0], bins=bins)[0].astype(np.float64)
        pred_frac = pred_hist / max(pred_hist.sum(), 1.0)
        max_f = max(float(true_frac.max()), float(pred_frac.max()), 0.05) * 1.12

        lines.append(f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>')
        lines.append(f'<text x="{x0 + pw / 2:.1f}" y="{y0 - 8}" text-anchor="middle" font-size="12" font-weight="bold" fill="#1e293b">{escape(mkey)}</text>')
        for b in range(20):
            bx = x0 + 4 + b * ((pw - 8) / 20.0)
            bw = ((pw - 8) / 20.0) * 0.44
            th = (true_frac[b] / max_f) * ph
            ph_bar = (pred_frac[b] / max_f) * ph
            lines.append(f'<rect x="{bx:.1f}" y="{y0 + ph - th:.1f}" width="{bw:.1f}" height="{th:.1f}" fill="#2563eb" opacity="0.72"/>')
            lines.append(f'<rect x="{bx + bw:.1f}" y="{y0 + ph - ph_bar:.1f}" width="{bw:.1f}" height="{ph_bar:.1f}" fill="#d97706" opacity="0.82"/>')
        lines.append(f'<text x="{x0}" y="{y0 + ph + 15}" font-size="10" fill="#475569">0.0</text>')
        lines.append(f'<text x="{x0 + pw / 2:.1f}" y="{y0 + ph + 15}" text-anchor="middle" font-size="10" fill="#475569">0.5</text>')
        lines.append(f'<text x="{x0 + pw}" y="{y0 + ph + 15}" text-anchor="end" font-size="10" fill="#475569">1.0</text>')
        lines.append(f'<text x="{x0 - 4}" y="{y0 + 10}" text-anchor="end" font-size="9" fill="#64748b">{max_f * 100:.0f}%</text>')

    lines.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def _plot_cross_population_bars(
    populations_data: Mapping[str, Mapping[str, float | None]],
    model_order: Sequence[str],
    out_path: Path,
    *,
    title: str,
    y_label: str,
) -> Path:
    """Grouped bar chart comparing a single macro metric across populations (Val, Comp., Test, OOD)."""
    pops = list(populations_data.keys())
    colors = ["#64748b", "#2563eb", "#059669", "#dc2626"]
    w, h = 940, 440
    x0, y0, pw, ph = 78, 62, 820, 275
    vals = [
        float(populations_data[p].get(m))
        for p in pops
        for m in model_order
        if populations_data[p].get(m) is not None
    ]
    max_y = max(vals) * 1.18 if vals else 1.0
    max_y = max(max_y, 0.05)

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
        'style="background:#ffffff;font-family:sans-serif;">',
        f'<text x="{w / 2:.1f}" y="28" text-anchor="middle" font-size="16" font-weight="bold" fill="#111827">{escape(title)}</text>',
        f'<rect x="{x0}" y="{y0}" width="{pw}" height="{ph}" fill="#f8fafc" stroke="#cbd5e1"/>',
    ]
    for k in range(5):
        frac = k / 4.0
        gy = y0 + ph - frac * ph
        lines.append(f'<line x1="{x0}" y1="{gy:.1f}" x2="{x0 + pw}" y2="{gy:.1f}" stroke="#e2e8f0"/>')
        lines.append(f'<text x="{x0 - 8}" y="{gy + 4:.1f}" text-anchor="end" font-size="11" fill="#475569">{frac * max_y:.3f}</text>')

    group_w = pw / max(len(model_order), 1)
    bar_w = min(28.0, (group_w * 0.78) / max(len(pops), 1))
    for mi, mkey in enumerate(model_order):
        gx = x0 + mi * group_w + group_w * 0.5
        total_bw = bar_w * len(pops)
        start_x = gx - total_bw / 2.0
        for pi, pop in enumerate(pops):
            v = populations_data[pop].get(mkey)
            bx = start_x + pi * bar_w
            if v is not None:
                bh = (float(v) / max_y) * ph
                by = y0 + ph - bh
                col = colors[pi % len(colors)]
                lines.append(f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w - 2:.1f}" height="{bh:.1f}" fill="{col}" opacity="0.88"/>')
                lines.append(f'<text x="{bx + (bar_w - 2) / 2:.1f}" y="{by - 4:.1f}" text-anchor="middle" font-size="9" fill="#1e293b">{float(v):.3f}</text>')
        lines.append(f'<text x="{gx:.1f}" y="{y0 + ph + 18}" text-anchor="middle" font-size="11" font-weight="bold" fill="#1e293b">{escape(mkey)}</text>')

    lines.append(f'<text x="20" y="{y0 + ph / 2:.1f}" text-anchor="middle" font-size="11" fill="#334155" transform="rotate(-90 20 {y0 + ph / 2:.1f})">{escape(y_label)}</text>')
    lx, ly = x0, y0 + ph + 54
    for pi, pop in enumerate(pops):
        col = colors[pi % len(colors)]
        lines.append(f'<rect x="{lx}" y="{ly - 10}" width="14" height="12" fill="{col}" opacity="0.88"/>')
        lines.append(f'<text x="{lx + 20}" y="{ly}" font-size="11" fill="#1e293b">{escape(pop)}</text>')
        lx += 210

    lines.append("</svg>")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def run_final_evaluation(
    *,
    protocol_path: Path = DEFAULT_PROTOCOL,
    output_dir: Path = DEFAULT_OUT_DIR,
    sessions_root: Path = DEFAULT_SESSIONS_ROOT,
    device_name: str = "auto",
    batch_size: int = 64,
    authorize_protected_holdout_eval: bool = False,
) -> dict[str, Any]:
    """Execute E05-I7 protected final evaluation on `test` and `ood`."""
    t0 = time.monotonic()
    # Fail closed unless explicitly authorized for E05-I7
    for split in ("test", "ood"):
        enforce_split_access(split, allow_holdout_eval=authorize_protected_holdout_eval)

    proto_p = Path(protocol_path).resolve()
    out_dir = Path(output_dir).resolve()
    sess_root = Path(sessions_root).resolve()
    plots_dir = out_dir / "plots"
    preds_dir = out_dir / "predictions"
    plots_dir.mkdir(parents=True, exist_ok=True)
    preds_dir.mkdir(parents=True, exist_ok=True)

    protocol = json.loads(proto_p.read_text(encoding="utf-8"))
    protocol_sha = sha256_file(proto_p)
    snap_path = (ROOT / protocol["snapshot"]["snapshot_relpath"]).resolve()
    expected_digest = protocol["snapshot"]["manifest_digest"]
    device = resolve_device(device_name)
    hw_info = collect_hardware_info(device)

    _log(f"Iniciando E05-I7 Avaliacao Final Protegida (device={device}, protocol_sha={protocol_sha[:12]}...)", t0)

    # Verify frozen V3 snapshot integrity + source session eligibility before AND after evaluation
    with verified_snapshot_guard(snap_path, sessions_root=sess_root) as (manifest, check_runtime):
        if manifest["manifest_digest"] != expected_digest:
            raise ValueError(
                f"Snapshot digest mismatch: expected {expected_digest}, got {manifest['manifest_digest']}"
            )
        target_hz = int(manifest["config"]["sampling"]["target_hz"])
        nominal_dt_ms = 1000.0 / float(target_hz)
        _log(f"Snapshot V3 verificado (digest={expected_digest[:16]}..., target_hz={target_hz}).", t0)

        # Verify every frozen candidate checkpoint & config before running inference
        candidates = protocol["frozen_candidates"]
        verified_candidates: list[dict[str, Any]] = []
        for cand in candidates:
            ckpt_p = (ROOT / cand["checkpoint_relpath"]).resolve()
            cfg_p = (ROOT / cand["config_relpath"]).resolve()
            rs_p = ckpt_p.parent / "run_state.json"
            if not (ckpt_p.is_file() and cfg_p.is_file() and rs_p.is_file()):
                raise FileNotFoundError(f"Missing artifact for candidate {cand['key']}: {ckpt_p}")
            ckpt_sha = sha256_file(ckpt_p)
            cfg_sha = sha256_file(cfg_p)
            rs = json.loads(rs_p.read_text(encoding="utf-8"))
            if ckpt_sha != cand["checkpoint_sha256"]:
                raise ValueError(f"Checkpoint SHA-256 mismatch for {cand['key']}: {ckpt_sha} != {cand['checkpoint_sha256']}")
            if cfg_sha != cand["config_sha256"]:
                raise ValueError(f"Config SHA-256 mismatch for {cand['key']}: {cfg_sha} != {cand['config_sha256']}")
            if rs.get("status") != "completed" or not rs.get("promotable", False):
                raise ValueError(f"Candidate {cand['key']} is not completed/promotable.")
            if rs["checkpoints"]["best.pt"]["sha256"] != ckpt_sha:
                raise ValueError(f"run_state.json best.pt SHA mismatch for {cand['key']}.")
            verified_candidates.append({**cand, "checkpoint_path": ckpt_p})
            _log(f"  [OK] Candidato verificado: {cand['key']} ({cand['run_id']}, sha256={ckpt_sha[:12]}...)", t0)

        # Fit non-visual statistical baselines strictly on V3 train targets
        _log("Ajustando baselines estatisticos BC-00A/B/C exclusivamente sobre train V3...", t0)
        y_train_v3 = _load_train_targets_for_baselines(snap_path, frozenset())
        b_neutral = NeutralBaseline().fit(y_train_v3)
        b_mean = MeanBaseline().fit(y_train_v3)
        b_median = MedianBaseline().fit(y_train_v3)
        b_pers = PersistenceBaseline()

        splits_results: dict[str, Any] = {}
        predictions_manifest: dict[str, Any] = {}
        contracts_verified: dict[str, Any] = {}
        summary_rows: list[dict[str, Any]] = []
        axis_rows: list[dict[str, Any]] = []
        throttle_rows: list[dict[str, Any]] = []

        for split in ("test", "ood"):
            pop_spec = protocol["protected_populations"][split]
            _log(
                f"=== Avaliando particao protegida '{split}' (sessao={pop_spec['session_id']}, mapa={pop_spec['map']}) ===",
                t0,
            )
            ref_ds = BCDataset(
                snap_path,
                split=split,
                sequence_length=1,
                normalize=False,
                verify_source_eligibility=False,
                manifest=manifest,
            )
            n_samples = len(ref_ds)
            if n_samples != int(pop_spec["expected_sampled_frames"]):
                raise ValueError(
                    f"Split '{split}' sample count mismatch: expected {pop_spec['expected_sampled_frames']}, got {n_samples}"
                )
            meta_rows = [ref_ds.get_sample_metadata(i) for i in range(n_samples)]
            sessions_seen = sorted({str(m["session_id"]) for m in meta_rows})
            maps_seen = sorted({str(m["map"]) for m in meta_rows})
            if sessions_seen != [pop_spec["session_id"]] or maps_seen != [pop_spec["map"]]:
                raise ValueError(
                    f"Split '{split}' identity mismatch: sessions={sessions_seen}, maps={maps_seen}"
                )
            y_true = np.asarray(
                [[m["throttle"], m["yaw"], m["pitch"], m["roll"]] for m in meta_rows],
                dtype=np.float64,
            )

            split_models: dict[str, Any] = {}
            neural_preds_for_plot: dict[str, np.ndarray] = {}

            # 1. Baselines BC-00A/B/C (non-visual constants)
            for b_key, b_role, y_b in (
                ("BC-00A Neutral", "non_visual_constant_baseline", b_neutral.predict(n_samples)),
                ("BC-00B Mean", "non_visual_constant_baseline", b_mean.predict(n_samples)),
                ("BC-00C Median", "non_visual_constant_baseline", b_median.predict(n_samples)),
            ):
                bundle = _evaluate_predictions_bundle(y_true, y_b, meta_rows, nominal_dt_ms=nominal_dt_ms)
                bundle["model_role"] = b_role
                split_models[b_key] = bundle

            # 2. BC-00D Persistence (strictly diagnostic temporal reference; aligned intrasegment t-1)
            pers_idx, pers_yt, pers_yp = b_pers.predict_aligned(
                y_true,
                session_ids=[str(m["session_id"]) for m in meta_rows],
                segment_ids=[int(m["segment_id"]) for m in meta_rows],
                capture_ns=[int(m["capture_ns"]) for m in meta_rows],
            )
            pers_meta = [meta_rows[i] for i in pers_idx]
            pers_bundle = _evaluate_predictions_bundle(pers_yt, pers_yp, pers_meta, nominal_dt_ms=nominal_dt_ms)
            pers_bundle["model_role"] = "diagnostic_temporal_reference_not_operational_visual_model"
            pers_bundle["note"] = (
                "Referencia diagnostica de autocorrelacao (acao humana real em t-1 intrassegmento). "
                "NAO e um modelo visual operacional equivalente."
            )
            split_models["BC-00D Persistence (Diag.)"] = pers_bundle

            # 3. Five frozen neural candidates via official `load_model_from_checkpoint()`
            for idx_c, cand in enumerate(verified_candidates, start=1):
                ckey = cand["key"]
                _log(f"  [{split}] Inferencia [{idx_c}/{len(verified_candidates)}] {ckey} ({cand['run_id']})...", t0)
                model, ckpt = load_model_from_checkpoint(cand["checkpoint_path"], device=device)
                if ckpt["run_id"] != cand["run_id"] or ckpt["seed"] != 42 or ckpt["epoch"] != cand["best_epoch"]:
                    raise ValueError(f"Checkpoint metadata mismatch for {ckey}")
                contract = get_checkpoint_inference_contract(ckpt)
                if (
                    contract["public_output_space"] != "physical"
                    or contract["forward_returns_physical"] is not True
                    or contract["apply_external_throttle_decode"] is not False
                ):
                    raise ValueError(f"Inference contract violation for {ckey}: {contract}")
                norm = RGBNormalizer.from_dict(ckpt["normalization"])
                if not np.allclose(norm.mean, cand["normalization_mean"], atol=1e-5) or not np.allclose(
                    norm.std, cand["normalization_std"], atol=1e-5
                ):
                    raise ValueError(f"RGB normalization mismatch for {ckey}: {norm.to_dict()}")
                contracts_verified[ckey] = {
                    "contract": contract,
                    "normalization": norm.to_dict(),
                    "best_epoch": int(ckpt["epoch"]),
                    "checkpoint_sha256": cand["checkpoint_sha256"],
                }

                eval_ds = BCDataset(
                    snap_path,
                    split=split,
                    sequence_length=1,
                    normalize=True,
                    normalizer=norm,
                    verify_source_eligibility=False,
                    manifest=manifest,
                )
                y_pred = _predict_model_on_dataset(model, eval_ds, device, batch_size=batch_size)
                neural_preds_for_plot[ckey] = y_pred

                pred_file = preds_dir / f"{split}_{cand['run_id']}_predictions.parquet"
                pred_meta = _save_predictions_parquet(pred_file, meta_rows, y_true, y_pred)
                predictions_manifest.setdefault(split, {})[ckey] = pred_meta

                bundle = _evaluate_predictions_bundle(y_true, y_pred, meta_rows, nominal_dt_ms=nominal_dt_ms)
                bundle["model_role"] = cand["priority_tier"]
                bundle["run_id"] = cand["run_id"]
                bundle["architecture"] = cand["architecture"]
                bundle["best_epoch"] = cand["best_epoch"]
                bundle["checkpoint_sha256"] = cand["checkpoint_sha256"]
                bundle["predictions_parquet"] = pred_meta
                split_models[ckey] = bundle

            check_runtime()
            splits_results[split] = {
                "split": split,
                "session_id": pop_spec["session_id"],
                "map": pop_spec["map"],
                "n_samples": n_samples,
                "models": split_models,
            }

            # Generate comparative SVG plots per split (neural candidates + non-visual constants where appropriate)
            neural_only = {c["key"]: split_models[c["key"]] for c in verified_candidates}
            for section, mkey_plot, ylabel, fname in (
                ("regression", "mae", "MAE (fisico)", f"{split}_mae.svg"),
                ("regression", "rmse", "RMSE (fisico)", f"{split}_rmse.svg"),
                ("regression", "active_mae", "Active-MAE", f"{split}_active_mae.svg"),
                ("activity_metrics", "active_f1", "Active F1", f"{split}_active_f1.svg"),
                ("event_metrics", "event_f1", "Event F1 (±150 ms)", f"{split}_event_f1.svg"),
                ("diagnostics", "pred_to_true_std_ratio", "Std Ratio (pred/true)", f"{split}_std_ratio.svg"),
                ("activity_metrics", "false_activation_rate", "False Activation Rate", f"{split}_far.svg"),
            ):
                plot_metric_comparison(
                    {k: v[section] for k, v in neural_only.items()},
                    metric_key=mkey_plot,
                    title=f"E05-I7 {split.upper()} ({pop_spec['map']}) | {ylabel}",
                    y_label=ylabel,
                    out_path=plots_dir / fname,
                )
            _plot_throttle_distributions_panel(
                y_true,
                neural_preds_for_plot,
                plots_dir / f"{split}_throttle_distributions.svg",
                title=f"E05-I7 {split.upper()} ({pop_spec['map']}, N={n_samples}) — Distribuicao de Throttle",
            )

            # Populate CSV rows
            for mkey, rep in split_models.items():
                mc = rep["regression"]["macro"]
                am = rep["activity_metrics"]["macro"]
                em = rep["event_metrics"]["macro"]
                da = rep["diagnostics"]["per_axis"]
                col_n = sum(1 for ax in TARGET_ORDER if da[ax]["collapse_flag_low_std"])
                it = rep["intermediate_throttle"]
                thr_tr = rep["activity_metrics"]["throttle_power_analysis"]["transitions"]
                summary_rows.append({
                    "split": split,
                    "session_id": pop_spec["session_id"],
                    "map": pop_spec["map"],
                    "model": mkey,
                    "role": rep["model_role"],
                    "n_samples": rep["n_samples"],
                    "macro_mae": mc["macro_mae"],
                    "macro_rmse": mc["macro_rmse"],
                    "macro_active_mae": mc["macro_active_mae"],
                    "macro_neutral_mae": mc["macro_neutral_mae"],
                    "macro_active_f1": am["macro_active_f1"],
                    "macro_event_f1": em["macro_event_f1"],
                    "macro_far": am["macro_false_activation_rate"],
                    "macro_dir_acc_true_active": am["macro_direction_accuracy_on_true_active"],
                    "collapse_axes": col_n,
                    "intermediate_throttle_mae": it["mae"],
                    "throttle_sat_low_frac": da["throttle"]["saturation_pred_low_frac"],
                    "throttle_sat_high_frac": da["throttle"]["saturation_pred_high_frac"],
                })
                throttle_rows.append({
                    "split": split,
                    "map": pop_spec["map"],
                    "model": mkey,
                    "role": rep["model_role"],
                    "n_total": rep["n_samples"],
                    "intermediate_n": it["n_samples"],
                    "intermediate_frac": it["frac_samples"],
                    "intermediate_mae": it["mae"],
                    "intermediate_rmse": it["rmse"],
                    "intermediate_bias": it["bias"],
                    "intermediate_pred_in_range_frac": it["pred_in_range_frac"],
                    "intermediate_pred_high_sat_frac": it["pred_high_sat_on_intermediate_frac"],
                    "sat_pred_low_frac": da["throttle"]["saturation_pred_low_frac"],
                    "sat_pred_high_frac": da["throttle"]["saturation_pred_high_frac"],
                    "sat_true_low_frac": da["throttle"]["saturation_true_low_frac"],
                    "sat_true_high_frac": da["throttle"]["saturation_true_high_frac"],
                    "rising_dir_acc": thr_tr["rising"]["delta_direction_accuracy"],
                    "falling_dir_acc": thr_tr["falling"]["delta_direction_accuracy"],
                    "pred_p05": da["throttle"]["pred_distribution"]["p05"],
                    "pred_p50": da["throttle"]["pred_distribution"]["p50"],
                    "pred_p95": da["throttle"]["pred_distribution"]["p95"],
                    "true_p05": da["throttle"]["true_distribution"]["p05"],
                    "true_p50": da["throttle"]["true_distribution"]["p50"],
                    "true_p95": da["throttle"]["true_distribution"]["p95"],
                })
                for ax in TARGET_ORDER:
                    ra = rep["regression"]["per_axis"][ax]
                    aa = rep["activity_metrics"]["per_axis"][ax]
                    ea = rep["event_metrics"]["per_axis"][ax]
                    d_ax = da[ax]
                    axis_rows.append({
                        "split": split,
                        "map": pop_spec["map"],
                        "model": mkey,
                        "role": rep["model_role"],
                        "axis": ax,
                        "mae": ra["mae"],
                        "rmse": ra["rmse"],
                        "bias": ra["bias"],
                        "r2": ra["r2"],
                        "pearson_r": ra["pearson_r"],
                        "active_mae": ra["active_mae"],
                        "neutral_mae": ra["neutral_mae"],
                        "active_precision": aa["active_precision"],
                        "active_recall": aa["active_recall"],
                        "active_f1": aa["active_f1"],
                        "false_activation_rate": aa["false_activation_rate"],
                        "direction_accuracy_true_active": aa["direction_and_intensity"]["direction_accuracy_on_true_active"],
                        "event_precision": ea["event_precision"],
                        "event_recall": ea["event_recall"],
                        "event_f1": ea["event_f1"],
                        "onset_delay_mean_ms": ea["onset_delay_ms"]["mean"],
                        "onset_delay_median_ms": ea["onset_delay_ms"]["median"],
                        "std_ratio": d_ax["pred_to_true_std_ratio"],
                        "collapse_flag_low_std": d_ax["collapse_flag_low_std"],
                        "sat_pred_low_frac": d_ax["saturation_pred_low_frac"],
                        "sat_pred_high_frac": d_ax["saturation_pred_high_frac"],
                        "pred_mean": d_ax["pred_distribution"]["mean"],
                        "pred_std": d_ax["pred_distribution"]["std"],
                        "pred_p05": d_ax["pred_distribution"]["p05"],
                        "pred_p50": d_ax["pred_distribution"]["p50"],
                        "pred_p95": d_ax["pred_distribution"]["p95"],
                        "true_mean": d_ax["true_distribution"]["mean"],
                        "true_std": d_ax["true_distribution"]["std"],
                        "true_p05": d_ax["true_distribution"]["p05"],
                        "true_p50": d_ax["true_distribution"]["p50"],
                        "true_p95": d_ax["true_distribution"]["p95"],
                    })

        # Cross-population comparison SVGs (Historical Val, Complementary Global [where available], Test Freestyle, OOD Warehouse)
        _log("Gerando graficos comparativos entre populacoes (Val, Complementares, Test, OOD)...", t0)
        hist_val_mae: dict[str, float | None] = {}
        hist_val_ef1: dict[str, float | None] = {}
        comp_mae: dict[str, float | None] = {}
        comp_ef1: dict[str, float | None] = {}
        v5_cmp_path = ROOT / "experiments/behavioral_cloning/BC-01/comparison_v3_vs_v5/comparison.json"
        arch_cmp_path = ROOT / "experiments/behavioral_cloning/architecture_comparison_metrics_v2/architecture_comparison.json"
        if v5_cmp_path.is_file():
            v5_cmp = json.loads(v5_cmp_path.read_text(encoding="utf-8"))
            map_v5 = {"BC-01 V3": "V3", "BC-01 V5-B": "V5-B", "BC-01 V5-A": "V5-A", "BC-01 V4-C": "V4-C"}
            for ckey, vkey in map_v5.items():
                if vkey in v5_cmp["populations"]["i5_c_controlled_602"]:
                    r_h = v5_cmp["populations"]["i5_c_controlled_602"][vkey]
                    hist_val_mae[ckey] = r_h["regression"]["macro"]["macro_mae"]
                    hist_val_ef1[ckey] = r_h["event_metrics"]["macro"]["macro_event_f1"]
                if vkey in v5_cmp["populations"]["complementares_global"]:
                    r_c = v5_cmp["populations"]["complementares_global"][vkey]
                    comp_mae[ckey] = r_c["regression"]["macro"]["macro_mae"]
                    comp_ef1[ckey] = r_c["event_metrics"]["macro"]["macro_event_f1"]
        if arch_cmp_path.is_file():
            arch_cmp = json.loads(arch_cmp_path.read_text(encoding="utf-8"))
            bc03_full = arch_cmp.get("full_validation_by_architecture", {}).get("BC-03")
            if bc03_full:
                hist_val_mae["BC-03 MobileNetV3"] = bc03_full["macro"]["macro_mae"]["mean"]
                hist_val_ef1["BC-03 MobileNetV3"] = bc03_full["event_macro"]["macro_event_f1"]["mean"]

        model_order = [c["key"] for c in verified_candidates]
        _plot_cross_population_bars(
            {
                "Val Historica (N=602)": hist_val_mae,
                "Complementares (N=7207)": comp_mae,
                "Test Freestyle (N=863)": {k: splits_results["test"]["models"][k]["regression"]["macro"]["macro_mae"] for k in model_order},
                "OOD Warehouse (N=838)": {k: splits_results["ood"]["models"][k]["regression"]["macro"]["macro_mae"] for k in model_order},
            },
            model_order,
            plots_dir / "cross_population_macro_mae.svg",
            title="E05-I7 — Macro MAE entre Populacoes (Val, Complementares, Test Freestyle, OOD Warehouse)",
            y_label="Macro MAE (fisico)",
        )
        _plot_cross_population_bars(
            {
                "Val Historica (N=602)": hist_val_ef1,
                "Complementares (N=7207)": comp_ef1,
                "Test Freestyle (N=863)": {k: splits_results["test"]["models"][k]["event_metrics"]["macro"]["macro_event_f1"] for k in model_order},
                "OOD Warehouse (N=838)": {k: splits_results["ood"]["models"][k]["event_metrics"]["macro"]["macro_event_f1"] for k in model_order},
            },
            model_order,
            plots_dir / "cross_population_event_f1.svg",
            title="E05-I7 — Macro Event F1 (±150 ms) entre Populacoes",
            y_label="Macro Event F1",
        )

    # Persist outputs outside the snapshot guard (final verification succeeded!)
    _write_csv(out_dir / "summary_by_model.csv", list(summary_rows[0].keys()), summary_rows)
    _write_csv(out_dir / "metrics_by_axis.csv", list(axis_rows[0].keys()), axis_rows)
    _write_csv(out_dir / "throttle_analysis.csv", list(throttle_rows[0].keys()), throttle_rows)

    consolidated = {
        "evaluation_id": "E05-I7",
        "executed_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "protocol_sha256": protocol_sha,
        "snapshot_id": protocol["snapshot"]["snapshot_id"],
        "snapshot_manifest_digest": expected_digest,
        "activity_metrics_version": ACTIVITY_METRICS_VERSION,
        "event_metrics_version": EVENT_METRICS_VERSION,
        "splits": splits_results,
    }
    consolidated_path = out_dir / "metrics_consolidated.json"
    consolidated_path.write_text(json.dumps(consolidated, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    eval_manifest = {
        "evaluation_id": "E05-I7",
        "executed_at_utc": consolidated["executed_at_utc"],
        "reference_commits": protocol["reference_commits"],
        "protocol_relpath": proto_p.relative_to(ROOT).as_posix() if proto_p.is_relative_to(ROOT) else str(proto_p),
        "protocol_sha256": protocol_sha,
        "snapshot_id": protocol["snapshot"]["snapshot_id"],
        "snapshot_manifest_digest": expected_digest,
        "default_holdout_guard_intact": True,
        "one_shot_holdout_authorization_used": bool(authorize_protected_holdout_eval),
        "hardware": {
            "device_type": hw_info["device_type"],
            "device_name": hw_info["device_name"],
            "python": hw_info["python"],
            "torch": hw_info["torch"],
            "cuda_runtime": hw_info["cuda_runtime"],
        },
        "contracts_and_normalizations_verified": contracts_verified,
        "predictions_local_parquet": predictions_manifest,
        "generated_artifacts": {
            "metrics_consolidated_json_sha256": sha256_file(consolidated_path),
            "summary_by_model_csv_sha256": sha256_file(out_dir / "summary_by_model.csv"),
            "metrics_by_axis_csv_sha256": sha256_file(out_dir / "metrics_by_axis.csv"),
            "throttle_analysis_csv_sha256": sha256_file(out_dir / "throttle_analysis.csv"),
            "plots_count": len(list(plots_dir.glob("*.svg"))),
        },
        "total_time_s": round(time.monotonic() - t0, 3),
    }
    manifest_path = out_dir / "evaluation_manifest.json"
    manifest_path.write_text(json.dumps(eval_manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    _log(
        f"E05-I7 concluida com sucesso em {eval_manifest['total_time_s']:.2f}s. "
        f"Artefatos em {out_dir.relative_to(ROOT) if out_dir.is_relative_to(ROOT) else out_dir}",
        t0,
    )
    return consolidated


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--sessions-root", type=Path, default=DEFAULT_SESSIONS_ROOT)
    parser.add_argument("--device", choices=("cuda", "cpu", "auto"), default="auto")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--authorize-protected-holdout-eval",
        action="store_true",
        help="Explicitly authorize one-shot E05-I7 evaluation on protected test and ood splits.",
    )
    args = parser.parse_args()
    run_final_evaluation(
        protocol_path=args.protocol,
        output_dir=args.output_dir,
        sessions_root=args.sessions_root,
        device_name=args.device,
        batch_size=args.batch_size,
        authorize_protected_holdout_eval=args.authorize_protected_holdout_eval,
    )


if __name__ == "__main__":
    main()
