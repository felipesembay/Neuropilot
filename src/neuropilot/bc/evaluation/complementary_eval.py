"""Complementary independent validation evaluator preserving each checkpoint's original RGB normalization (E05-I4.2).

Evaluates any set of BC-01 checkpoints (e.g. V1, V2.1, V3) on officially eligible complementary
validation sessions (e.g. `val_takeoff_landing_01`, `val_obstacles_01`) without:
- mixing results with historical validation `i5_c_controlled`,
- modifying any training snapshot or checkpoint normalization,
- accessing locked holdout splits (`test`, `ood`).
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any, Sequence

import numpy as np
import pyarrow.parquet as pq
import torch

from neuropilot.bc.config import TARGET_ORDER
from neuropilot.bc.evaluation.diagnostics import compute_prediction_diagnostics
from neuropilot.bc.evaluation.metrics import evaluate_predictions
from neuropilot.bc.sampling import select_segment_frame_indices
from neuropilot.bc.snapshot import decode_selected_frames_rgb24
from neuropilot.bc.training.trainer import (
    RunInvalidatedError,
    load_model_from_checkpoint,
    resolve_device,
    sha256_file,
)
from neuropilot.bc.transforms import RGBNormalizer, rgb_uint8_to_tensor
from neuropilot.recorder import segments as seg
from neuropilot.recorder.config import SessionPaths
from neuropilot.recorder.validator import eligible_frame_snapshot

LOCKED_HOLDOUT_SESSION_IDS = frozenset({"20261214-161027", "20261213-162128"})


def _load_verified_complementary_session(
    session_dir: Path,
    *,
    width: int = 224,
    height: int = 126,
    target_hz: int = 20,
    expected_capture_sha256: str | None = None,
) -> dict[str, Any]:
    """Validate an independent complementary session under official `eligible_frame_snapshot` and decode 20 Hz RGB frames."""
    sdir = Path(session_dir).resolve()
    sid = sdir.name
    if sid in LOCKED_HOLDOUT_SESSION_IDS:
        raise PermissionError(f"Session '{sid}' is a locked holdout (test/ood) and cannot be used here.")
    paths = SessionPaths(sdir)

    with eligible_frame_snapshot(sdir) as frames_fn:
        capture = json.loads(paths.capture_evidence.read_text())
        original_sha = capture["checksums"]["session.mp4"]["sha256"]
        if expected_capture_sha256 is not None and original_sha != expected_capture_sha256:
            raise ValueError(f"Unexpected recording identity for {sid}")
        quality = json.loads(paths.quality_report.read_text())
        eligible_ids = list(frames_fn())
        boundaries = seg.starts(paths)
        segments_list: list[list[int]] = []
        run: list[int] = []
        for fid in eligible_ids:
            if run and (fid != run[-1] + 1 or fid in boundaries):
                segments_list.append(run)
                run = []
            run.append(fid)
        if run:
            segments_list.append(run)

        ftable = pq.read_table(paths.frames, columns=["frame_id", "capture_ns", "valid"])
        dtable = pq.read_table(paths.dataset, columns=["frame_id", "capture_ns", "throttle", "yaw", "pitch", "roll", "valid"])
        total_frames = ftable.num_rows
        f_cap = ftable["capture_ns"].to_pylist()
        d_thr = dtable["throttle"].to_pylist()
        d_yaw = dtable["yaw"].to_pylist()
        d_pit = dtable["pitch"].to_pylist()
        d_rol = dtable["roll"].to_pylist()

        selected_fids: list[int] = []
        seg_ids: list[int] = []
        caps: list[int] = []
        targets: list[list[float]] = []

        for seg_idx, seg_fids in enumerate(segments_list):
            seg_caps = [int(f_cap[fid]) for fid in seg_fids]
            kept = select_segment_frame_indices(seg_caps, target_hz)
            for j in kept:
                fid = seg_fids[j]
                selected_fids.append(fid)
                seg_ids.append(seg_idx)
                caps.append(int(f_cap[fid]))
                targets.append([float(d_thr[fid]), float(d_yaw[fid]), float(d_pit[fid]), float(d_rol[fid])])

        rgb_frames = decode_selected_frames_rgb24(
            paths.video,
            selected_fids,
            expected_total_frames=total_frames,
            width=width,
            height=height,
        )

    return {
        "session_id": sid,
        "original_mp4_sha256": original_sha,
        "semantic_digest": quality["semantic"]["content_digest"],
        "eligible_frames": len(eligible_ids),
        "frames_rgb_uint8": rgb_frames,
        "frame_ids": selected_fids,
        "segment_ids": seg_ids,
        "capture_ns": caps,
        "targets": np.asarray(targets, dtype=np.float64),
    }


def predict_complementary_frames(model, normalizer, frames, device, batch_size) -> np.ndarray:
    """Predict physical commands with the checkpoint's RGB normalization."""
    n = len(frames)
    preds_list: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for start in range(0, n, batch_size):
            batch_t = torch.stack(
                [rgb_uint8_to_tensor(frames[i], normalizer) for i in range(start, min(start + batch_size, n))],
                dim=0,
            ).to(device)
            out = model(batch_t).detach().cpu().numpy().astype(np.float64)
            preds_list.append(out)
    return np.vstack(preds_list) if preds_list else np.empty((0, 4), dtype=np.float64)


def evaluate_checkpoints_on_complementary_sessions(
    *,
    checkpoint_paths: Sequence[Path],
    session_dirs: Sequence[Path],
    output_dir: Path,
    device_str: str = "auto",
    batch_size: int = 64,
) -> dict[str, Any]:
    """Evaluate checkpoints (V1/V2.1/V3) on complementary sessions using each checkpoint's own RGB normalization."""
    device = resolve_device(device_str)
    out_dir = Path(output_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    missing_sessions = [str(p) for p in session_dirs if not Path(p).is_dir()]
    existing_sessions = [Path(p).resolve() for p in session_dirs if Path(p).is_dir()]

    loaded_sessions: dict[str, dict[str, Any]] = {}
    ineligible_sessions: dict[str, str] = {}
    for sdir in existing_sessions:
        try:
            loaded_sessions[sdir.name] = _load_verified_complementary_session(sdir)
        except Exception as exc:
            ineligible_sessions[sdir.name] = f"{type(exc).__name__}: {exc}"

    results_by_session: dict[str, dict[str, Any]] = {sid: {} for sid in loaded_sessions}

    for cp in checkpoint_paths:
        ckpt_path = Path(cp).resolve()
        if not ckpt_path.is_file():
            continue
        state_p = ckpt_path.parent / "run_state.json"
        if state_p.is_file():
            st = json.loads(state_p.read_text(encoding="utf-8"))
            if st.get("status") == "invalid":
                raise RunInvalidatedError(f"Refusing to evaluate invalidated run: {ckpt_path}")

        model, ckpt = load_model_from_checkpoint(ckpt_path, device=device)
        norm_dict = ckpt.get("normalization")
        if not norm_dict:
            raise ValueError(f"Checkpoint lacks original normalization metadata: {ckpt_path}")
        normalizer = RGBNormalizer.from_dict(norm_dict)
        run_id = str(ckpt.get("run_id") or ckpt_path.parent.name)
        regime = str(ckpt.get("regime") or "unknown")
        seed = ckpt.get("seed")

        for sid, sdata in loaded_sessions.items():
            frames = sdata["frames_rgb_uint8"]
            y_true = sdata["targets"]
            n = len(y_true)
            y_pred = predict_complementary_frames(model, normalizer, frames, device, batch_size)

            metrics = evaluate_predictions(y_true, y_pred, session_ids=[sid] * n)
            diag = compute_prediction_diagnostics(
                y_true,
                y_pred,
                session_ids=[sid] * n,
                segment_ids=sdata["segment_ids"],
                frame_ids=sdata["frame_ids"],
                capture_ns=sdata["capture_ns"],
                top_k_errors=8,
            )
            results_by_session[sid][run_id] = {
                "run_id": run_id,
                "regime": regime,
                "seed": seed,
                "checkpoint_path": str(ckpt_path),
                "checkpoint_sha256": sha256_file(ckpt_path),
                "normalization_used": normalizer.to_dict(),
                "n_samples": n,
                "metrics": metrics,
                "diagnostics": diag,
            }

    payload = {
        "evaluated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "sessions_evaluated": sorted(loaded_sessions.keys()),
        "missing_sessions": missing_sessions,
        "ineligible_sessions": ineligible_sessions,
        "results_by_session": results_by_session,
    }
    (out_dir / "complementary_validation_results.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    (out_dir / "complementary_validation_results.md").write_text(
        _render_complementary_md(payload), encoding="utf-8"
    )
    return payload


def _fmt(v: float | None, d: int = 4) -> str:
    return "N/A" if v is None else f"{v:.{d}f}"


def _render_complementary_md(payload: dict[str, Any]) -> str:
    lines = [
        "# BC-01 — Avaliação em Validações Complementares (Normalização Original de Cada Checkpoint)",
        "",
        f"- **Avaliado em (UTC):** `{payload['evaluated_at_utc']}`",
        f"- **Sessões avaliadas:** `{payload['sessions_evaluated']}`",
        f"- **Sessões ausentes:** `{payload['missing_sessions']}`",
        f"- **Sessões inelegíveis (recusadas):** `{payload['ineligible_sessions']}`",
        "- **Nota:** resultados estritamente separados da validação histórica `i5_c_controlled`. Cada checkpoint utiliza sua própria normalização RGB original salva no arquivo `.pt`.",
        "",
    ]
    for sid, runs_map in payload["results_by_session"].items():
        lines.extend([
            f"## Sessão complementar: `{sid}`",
            "",
            "| Run ID | Regime | Seed | Macro MAE | Macro RMSE | Macro Active-MAE | Pitch StdRatio | Roll StdRatio | Yaw StdRatio | Thr StdRatio |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for rid, data in sorted(runs_map.items()):
            mc = data["metrics"]["macro"]
            dp = data["diagnostics"]["per_axis"]
            lines.append(
                f"| `{rid}` | `{data['regime']}` | {data['seed']} | {_fmt(mc['macro_mae'])} | {_fmt(mc['macro_rmse'])} | "
                f"{_fmt(mc['macro_active_mae'])} | {_fmt(dp['pitch']['pred_to_true_std_ratio'], 3)} | "
                f"{_fmt(dp['roll']['pred_to_true_std_ratio'], 3)} | {_fmt(dp['yaw']['pred_to_true_std_ratio'], 3)} | "
                f"{_fmt(dp['throttle']['pred_to_true_std_ratio'], 3)} |"
            )
        lines.append("")
    return "\n".join(lines) + "\n"


__all__ = ["evaluate_checkpoints_on_complementary_sessions"]
