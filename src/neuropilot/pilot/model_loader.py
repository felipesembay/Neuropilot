"""Trusted checkpoint discovery, provenance verification, and official contract loading (E06-I1)."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import torch

from neuropilot.bc.config import TARGET_ORDER
from neuropilot.bc.models.registry import get_model_input_shape
from neuropilot.bc.training.trainer import (
    get_checkpoint_inference_contract,
    load_checkpoint,
    load_model_from_checkpoint,
    resolve_device,
    sha256_file,
)
from neuropilot.bc.transforms import RGBNormalizer
from neuropilot.pilot.config import REPO_ROOT
from neuropilot.pilot.contracts import (
    PRIORITY_RUN_IDS,
    CheckpointDescriptor,
    PhysicalCommand,
    PilotSafetyError,
)


class CheckpointTrustError(PilotSafetyError):
    """Raised when a checkpoint is outside the trusted project root or fails provenance checks."""


@dataclass
class LoadedPilotModel:
    """Validated model instance ready for batch-size-1 inference under the official physical contract."""

    descriptor: CheckpointDescriptor
    model: torch.nn.Module
    normalizer: RGBNormalizer
    device: torch.device
    input_shape: tuple[int, ...]
    contract: dict[str, Any]

    def unload(self) -> None:
        """Explicitly drop references and release cached CUDA memory when switching models."""
        try:
            self.model.to("cpu")
        except Exception:
            pass
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()


def _assert_trusted_checkpoint_path(checkpoint_path: Path, trusted_models_root: Path) -> Path:
    resolved_root = Path(trusted_models_root).resolve()
    resolved_ckpt = Path(checkpoint_path).resolve()
    if not resolved_ckpt.is_file():
        raise CheckpointTrustError(f"Checkpoint file not found: {resolved_ckpt}")
    if not resolved_ckpt.is_relative_to(resolved_root):
        raise CheckpointTrustError(
            f"Refusing untrusted external checkpoint outside {resolved_root}: {resolved_ckpt}"
        )
    if resolved_ckpt.suffix != ".pt":
        raise CheckpointTrustError(f"Unsupported checkpoint extension: {resolved_ckpt.name}")
    if resolved_ckpt.name != "best.pt":
        raise CheckpointTrustError(
            f"E06-I1/I2 requires official pre-selected 'best.pt' checkpoints, got '{resolved_ckpt.name}'."
        )
    return resolved_ckpt


def _load_offline_metrics_lookup(experiments_root: Path) -> dict[str, dict[str, Any]]:
    """Read real offline metrics from published E05-I7 and V5 comparison CSVs (never fabricated)."""
    lookup: dict[str, dict[str, Any]] = {}
    exp_root = Path(experiments_root)

    # Map display key -> run_id for E05-I7 CSVs
    label_to_run = {meta[0]: run_id for run_id, meta in PRIORITY_RUN_IDS.items()}

    e05_i7_summary = exp_root / "final_evaluation_e05_i7" / "summary_by_model.csv"
    if e05_i7_summary.is_file():
        with e05_i7_summary.open("r", encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                run_id = label_to_run.get(row.get("model", ""))
                if not run_id:
                    continue
                split = row.get("split", "")
                if split not in ("test", "ood"):
                    continue
                lookup.setdefault(run_id, {})[f"e05_i7_{split}"] = {
                    "map": row.get("map"),
                    "n_samples": int(row["n_samples"]) if row.get("n_samples") else None,
                    "macro_mae": round(float(row["macro_mae"]), 4) if row.get("macro_mae") else None,
                    "macro_rmse": round(float(row["macro_rmse"]), 4) if row.get("macro_rmse") else None,
                    "macro_active_mae": round(float(row["macro_active_mae"]), 4) if row.get("macro_active_mae") else None,
                    "macro_active_f1": round(float(row["macro_active_f1"]), 4) if row.get("macro_active_f1") else None,
                    "macro_event_f1": round(float(row["macro_event_f1"]), 4) if row.get("macro_event_f1") else None,
                    "macro_far": round(float(row["macro_far"]), 4) if row.get("macro_far") else None,
                    "macro_dir_acc": round(float(row["macro_dir_acc_true_active"]), 4) if row.get("macro_dir_acc_true_active") else None,
                    "collapse_axes": int(row["collapse_axes"]) if row.get("collapse_axes") else None,
                    "intermediate_throttle_mae": round(float(row["intermediate_throttle_mae"]), 4) if row.get("intermediate_throttle_mae") else None,
                }

    overfit_v21 = exp_root / "BC-01" / "overfitting_revision_v2_1" / "overfitting_diagnostics_v2_1.json"
    if overfit_v21.is_file():
        ov_data = json.loads(overfit_v21.read_text(encoding="utf-8"))
        for item in ov_data.get("runs", []):
            rid = item.get("run_id")
            if rid:
                rev = item.get("revised_v2_1_overfitting") or {}
                lookup.setdefault(rid, {})["overfitting_v2_1"] = {
                    "comparison_space": rev.get("comparison_space"),
                    "best_epoch": rev.get("best_epoch"),
                    "val_over_train_at_best": (
                        round(float(rev["val_over_train_at_best_epoch"]), 4)
                        if rev.get("val_over_train_at_best_epoch") is not None
                        else None
                    ),
                    "best_val_loss_physical": (
                        round(float(rev["best_val_loss"]), 6)
                        if rev.get("best_val_loss") is not None
                        else None
                    ),
                }
    return lookup


def inspect_checkpoint(
    checkpoint_path: Path,
    *,
    models_root: Path = REPO_ROOT / "models" / "behavioral_cloning",
    experiments_root: Path = REPO_ROOT / "experiments" / "behavioral_cloning",
    offline_lookup: dict[str, dict[str, Any]] | None = None,
    repo_root: Path = REPO_ROOT,
) -> CheckpointDescriptor:
    """Validate trust, SHA-256, run_state provenance, normalization, and inference contract."""
    ckpt_p = _assert_trusted_checkpoint_path(checkpoint_path, models_root)
    run_dir = ckpt_p.parent
    run_state_p = run_dir / "run_state.json"
    if not run_state_p.is_file():
        raise CheckpointTrustError(f"Missing run_state.json provenance beside {ckpt_p}")

    rs = json.loads(run_state_p.read_text(encoding="utf-8"))
    if rs.get("status") != "completed" or not rs.get("promotable", False):
        raise CheckpointTrustError(
            f"Checkpoint run '{rs.get('run_id')}' is not completed/promotable "
            f"(status={rs.get('status')!r}, promotable={rs.get('promotable')!r})."
        )
    actual_sha = sha256_file(ckpt_p)
    recorded_sha = (rs.get("checkpoints") or {}).get("best.pt", {}).get("sha256")
    if not recorded_sha or actual_sha != recorded_sha:
        raise CheckpointTrustError(
            f"Checkpoint SHA-256 mismatch for {ckpt_p}: recorded={recorded_sha}, actual={actual_sha}."
        )

    ckpt = load_checkpoint(ckpt_p, map_location="cpu")
    contract = get_checkpoint_inference_contract(ckpt)
    if (
        contract["public_output_space"] != "physical"
        or contract["forward_returns_physical"] is not True
        or contract["apply_external_throttle_decode"] is not False
        or list(contract["target_order"]) != list(TARGET_ORDER)
    ):
        raise CheckpointTrustError(f"Incompatible inference contract in {ckpt_p}: {contract}")

    norm_raw = ckpt.get("normalization")
    if not isinstance(norm_raw, dict) or "mean" not in norm_raw or "std" not in norm_raw:
        raise CheckpointTrustError(f"Checkpoint missing RGB normalization metadata: {ckpt_p}")
    normalizer = RGBNormalizer.from_dict(norm_raw)  # validates 3 channels & positive stds

    model_cfg = ckpt.get("model_config") or {}
    inf_cfg = ckpt.get("inference_config") or {}
    ds_summary = ckpt.get("dataset_manifest_summary") or {}
    input_h = int(model_cfg.get("input_height", 126))
    input_w = int(model_cfg.get("input_width", 224))
    target_hz = int(inf_cfg.get("target_hz") or ds_summary.get("target_hz") or 20)
    run_id = str(ckpt.get("run_id") or run_dir.name)
    exp_id = str(ckpt.get("experiment_id") or run_dir.parent.name)

    meta = PRIORITY_RUN_IDS.get(run_id)
    if meta is not None:
        label, tier, notes = meta
    else:
        label = f"{exp_id} / {run_id}"
        tier = "other_verified"
        notes = f"Checkpoint oficial verificado ({contract['architecture']}, seed {ckpt.get('seed')})."

    lookup = offline_lookup if offline_lookup is not None else _load_offline_metrics_lookup(experiments_root)
    relpath = ckpt_p.relative_to(repo_root.resolve()).as_posix() if ckpt_p.is_relative_to(repo_root.resolve()) else str(ckpt_p)

    return CheckpointDescriptor(
        checkpoint_id=run_id,
        label=label,
        priority_tier=tier,
        notes=notes,
        experiment_id=exp_id,
        run_id=run_id,
        architecture=str(contract["architecture"]),
        checkpoint_relpath=relpath,
        checkpoint_sha256=actual_sha,
        checkpoint_bytes=int(ckpt_p.stat().st_size),
        best_epoch=int(ckpt.get("epoch", 0)),
        seed=int(ckpt.get("seed", 0)),
        sequence_length=int(contract["sequence_length"]),
        target_hz=target_hz,
        input_height=input_h,
        input_width=input_w,
        normalization_policy=str(norm_raw.get("policy") or norm_raw.get("computed_on") or "snapshot_train_only"),
        normalization={**normalizer.to_dict(), "policy": norm_raw.get("policy")},
        inference_contract=contract,
        snapshot_id=str(ckpt.get("snapshot_id") or ds_summary.get("snapshot_id") or ""),
        snapshot_manifest_digest=str(ckpt.get("snapshot_manifest_digest") or ds_summary.get("manifest_digest") or ""),
        offline_metrics=lookup.get(run_id, {}),
    )


def discover_checkpoints(
    *,
    models_root: Path = REPO_ROOT / "models" / "behavioral_cloning",
    experiments_root: Path = REPO_ROOT / "experiments" / "behavioral_cloning",
    include_non_priority: bool = True,
    repo_root: Path = REPO_ROOT,
) -> list[CheckpointDescriptor]:
    """Discover and verify official `best.pt` checkpoints, ordered with priority candidates first."""
    m_root = Path(models_root).resolve()
    if not m_root.is_dir():
        return []
    offline_lookup = _load_offline_metrics_lookup(experiments_root)
    found: list[CheckpointDescriptor] = []
    for best_p in sorted(m_root.rglob("best.pt")):
        run_id = best_p.parent.name
        if not include_non_priority and run_id not in PRIORITY_RUN_IDS:
            continue
        try:
            desc = inspect_checkpoint(
                best_p,
                models_root=m_root,
                experiments_root=experiments_root,
                offline_lookup=offline_lookup,
                repo_root=repo_root,
            )
            found.append(desc)
        except (CheckpointTrustError, ValueError, OSError):
            # Non-promotable (e.g. overfit_sanity) or incomplete runs are skipped cleanly.
            continue

    order_index = {rid: idx for idx, rid in enumerate(PRIORITY_RUN_IDS.keys())}
    found.sort(key=lambda d: (0 if d.run_id in order_index else 1, order_index.get(d.run_id, 999), d.run_id))
    return found


def resolve_checkpoint_path(
    checkpoint_id_or_path: str | Path,
    *,
    models_root: Path = REPO_ROOT / "models" / "behavioral_cloning",
    repo_root: Path = REPO_ROOT,
) -> Path:
    """Resolve either a `run_id` (e.g. `bc01_v5b_tanh_seed42`) or relative/absolute path inside `models_root`."""
    raw = str(checkpoint_id_or_path).strip()
    m_root = Path(models_root).resolve()
    # Direct path check first
    cand_p = Path(raw)
    if not cand_p.is_absolute():
        cand_p = (repo_root / cand_p).resolve()
    else:
        cand_p = cand_p.resolve()
    if cand_p.is_file():
        return _assert_trusted_checkpoint_path(cand_p, m_root)
    # Lookup by run_id under models_root/*/run_id/best.pt
    for match in sorted(m_root.glob(f"*/{raw}/best.pt")):
        return _assert_trusted_checkpoint_path(match, m_root)
    raise CheckpointTrustError(f"Official checkpoint not found for identifier: {checkpoint_id_or_path!r}")


def load_validated_model(
    checkpoint_id_or_path: str | Path,
    *,
    device: str = "auto",
    models_root: Path = REPO_ROOT / "models" / "behavioral_cloning",
    experiments_root: Path = REPO_ROOT / "experiments" / "behavioral_cloning",
    repo_root: Path = REPO_ROOT,
) -> LoadedPilotModel:
    """Load ONE validated official BC checkpoint via `load_model_from_checkpoint()` and run contract smoke check."""
    ckpt_p = resolve_checkpoint_path(checkpoint_id_or_path, models_root=models_root, repo_root=repo_root)
    descriptor = inspect_checkpoint(
        ckpt_p,
        models_root=models_root,
        experiments_root=experiments_root,
        repo_root=repo_root,
    )
    resolved_dev = resolve_device(device)
    model, ckpt = load_model_from_checkpoint(ckpt_p, device=resolved_dev)
    contract = get_checkpoint_inference_contract(ckpt)
    normalizer = RGBNormalizer.from_dict(ckpt["normalization"])
    input_shape = tuple(int(v) for v in get_model_input_shape(model, batch_size=1))

    # Mandatory smoke verification under inference_mode: physical bounds, finite, no double decode
    dummy = torch.zeros(input_shape, dtype=torch.float32, device=resolved_dev)
    with torch.inference_mode():
        out = model(dummy)
    if tuple(out.shape) != (1, 4):
        raise PilotSafetyError(f"Expected output shape (1, 4), got {tuple(out.shape)} for {descriptor.run_id}")
    PhysicalCommand.from_array(out.detach().cpu().float().numpy())

    return LoadedPilotModel(
        descriptor=descriptor,
        model=model,
        normalizer=normalizer,
        device=resolved_dev,
        input_shape=input_shape,
        contract=contract,
    )
