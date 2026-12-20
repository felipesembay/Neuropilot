"""Reusable PyTorch Behavioral Cloning training engine (E05-I4).

Guarantees:
- Wraps the entire training lifecycle in `verified_snapshot_guard()` (fail-closed).
- If final or mid-run snapshot verification fails, marks the run `status="invalid"` and
  `promotable=False` across model and experiment metadata so checkpoints cannot be promoted.
- Never accesses `test` or `ood` splits (train + val only; train-only in overfit mode).
- Supports AMP FP16 with GradScaler, AdamW, ReduceLROnPlateau, early stopping, NaN/Inf
  detection, SIGINT/SIGTERM graceful shutdown, atomic checkpoints, and full resume.
- Persists all required artifacts in `models/behavioral_cloning/<exp>/<run_id>/` and
  `experiments/behavioral_cloning/<exp>/<run_id>/`.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import resource
import signal
import time
from typing import Any, Callable, Mapping

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from neuropilot.bc.config import AXIS_CENTERS, TARGET_ORDER, TARGET_RANGES
from neuropilot.bc.dataloader import build_dataloader
from neuropilot.bc.dataset import BCDataset
from neuropilot.bc.manifest import SnapshotStaleOrRevokedError
from neuropilot.bc.models.registry import (
    build_model_from_config,
    get_model_input_shape,
    get_model_sequence_length,
)
from neuropilot.bc.snapshot import SnapshotIntegrityError, verified_snapshot_guard
from neuropilot.bc.training.config import BCTrainingConfig
from neuropilot.bc.action_representation import ActionRepresentation, V3_DIGEST
from neuropilot.bc.training.losses import (
    SmoothL1PerAxisLoss,
    compute_dataset_weighting_diagnostics,
)
from neuropilot.bc.training.terminal_ui import TrainingTerminalUI
from neuropilot.bc.transforms import resolve_normalizer

CHECKPOINT_FORMAT_VERSION = "1.1"

HISTORY_CSV_COLUMNS = (
    "epoch",
    "lr",
    "train_loss",
    "train_weighted_loss",
    "train_unweighted_loss",
    "val_loss",
    "val_normalized_loss",
    "val_unweighted_loss",
    "val_weighted_loss",
    "val_active_mae",
    "val_neutral_mae",
    "train_loss_throttle",
    "train_loss_yaw",
    "train_loss_pitch",
    "train_loss_roll",
    "val_loss_throttle",
    "val_loss_yaw",
    "val_loss_pitch",
    "val_loss_roll",
    "best_val_loss",
    "is_best",
    "early_stop_counter",
    "batches_this_epoch",
    "optimizer_steps_total",
    "optimizer_steps_attempted",
    "optimizer_steps_skipped_amp",
    "epoch_time_s",
    "train_samples_per_s",
    "peak_ram_rss_mib",
    "peak_vram_allocated_mib",
    "peak_vram_reserved_mib",
)


class TrainingNumericalError(RuntimeError):
    """Raised when NaN or Inf is detected in model outputs, loss, or gradients."""


class RunInvalidatedError(RuntimeError):
    """Raised when snapshot integrity or source eligibility fails during/after training."""


def set_deterministic_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch CPU/CUDA RNGs reproducibly."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _capture_rng_state(
    device: torch.device,
    *,
    dataloader_generator: torch.Generator | None = None,
) -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if device.type == "cuda" and torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state(device)
    if dataloader_generator is not None:
        state["dataloader_generator"] = dataloader_generator.get_state()
    return state


def _restore_rng_state(
    state: Mapping[str, Any],
    device: torch.device,
    *,
    dataloader_generator: torch.Generator | None = None,
) -> dict[str, bool]:
    restored = {"dataloader_generator": False}
    if not state:
        return restored
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch_cpu" in state:
        torch.set_rng_state(state["torch_cpu"])
    if device.type == "cuda" and torch.cuda.is_available() and "torch_cuda" in state:
        torch.cuda.set_rng_state(state["torch_cuda"], device)
    if dataloader_generator is not None and "dataloader_generator" in state:
        dataloader_generator.set_state(state["dataloader_generator"])
        restored["dataloader_generator"] = True
    return restored


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _atomic_torch_save(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def _write_history_csv(path: Path, history: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=HISTORY_CSV_COLUMNS)
        writer.writeheader()
        for row in history:
            writer.writerow({k: row.get(k) for k in HISTORY_CSV_COLUMNS})
    os.replace(tmp, path)


def resolve_device(requested: str) -> torch.device:
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested for training, but torch.cuda.is_available() is False.")
        return torch.device("cuda:0")
    if requested == "auto":
        return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    raise ValueError(f"Unsupported device: {requested!r}")


def collect_hardware_info(device: torch.device) -> dict[str, Any]:
    info: dict[str, Any] = {
        "hostname": platform.node(),
        "os": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": bool(torch.cuda.is_available()),
        "cuda_runtime": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "device_type": device.type,
        "device_name": "CPU",
        "vram_total_mib": None,
        "cpu_count": os.cpu_count(),
    }
    if device.type == "cuda" and torch.cuda.is_available():
        props = torch.cuda.get_device_properties(device)
        info["device_name"] = props.name
        info["vram_total_mib"] = round(props.total_memory / (1024**2), 2)
        info["compute_capability"] = f"{props.major}.{props.minor}"
    return info


def build_model_card_md(
    *,
    run_id: str,
    config: BCTrainingConfig,
    manifest: dict[str, Any],
    arch_trace: dict[str, Any],
    run_state: dict[str, Any],
    summary: dict[str, Any],
    normalization_meta: dict[str, Any] | None = None,
) -> str:
    params = arch_trace["parameters"]
    status = run_state.get("status", "unknown")
    promotable = run_state.get("promotable", False)
    norm_info = normalization_meta or manifest["normalization"]
    representation = getattr(config.model, "action_representation", ActionRepresentation.PHYSICAL)
    pretrained_meta = arch_trace.get("pretrained_metadata")
    pretrained_desc = (
        f"pretrained={pretrained_meta['weights_id']}, freeze_policy={pretrained_meta['freeze_policy']}"
        if pretrained_meta and pretrained_meta.get("pretrained")
        else "from scratch, pretrained=False"
    )
    lines = [
        f"# Model Card — `{config.experiment_id}` / `{run_id}`",
        "",
        f"- **Status:** `{status}` (`promotable={promotable}`)",
        f"- **Architecture:** `{config.model.architecture}` (`{pretrained_desc}`)",
        f"- **Temporal Window:** `T={config.sequence_length}` @ `{manifest['config']['sampling']['target_hz']} Hz`",
        f"- **Parameters:** `{params['total']:,}` (trainable: `{params['trainable']:,}`, frozen: `{params.get('frozen', params['total'] - params['trainable']):,}`)",
        f"- **Compute (per sample):** `{arch_trace['mmacs_per_sample']} MMACs` / `{arch_trace['mflops_per_sample']} MFLOPs`",
        f"- **FP32 Weight Size:** `{arch_trace['fp32_weights_mib']} MiB`",
        f"- **Regime:** `{config.regime}` (excluded train sessions: `{list(config.exclude_train_sessions)}`)",
        f"- **Seed:** `{config.seed}`",
        f"- **Batching:** `batch_size={config.batch_size}`, `grad_accum_steps={config.grad_accum_steps}`, `effective_batch_size={config.effective_batch_size}`",
        f"- **Learning Rates:** `head/base_lr={config.lr}`, `backbone_lr={config.backbone_lr}`",
        f"- **Snapshot:** `{manifest['snapshot_id']}` (`manifest_digest={manifest['manifest_digest']}`)",
        f"- **Normalization Policy:** `{config.normalization_policy}` (mean={norm_info['mean']}, std={norm_info['std']})",
        f"- **Action contract:** {representation.metadata()}. Physical outputs: throttle [0, 1], yaw/pitch/roll [-1, 1].",
        f"- **Optimization Loss:** `SmoothL1Loss(beta={config.smooth_l1_beta}, axis_weights={list(config.axis_weights)}, active_weight={config.active_weight}, neutral_weight={config.neutral_weight}, active_threshold={config.active_threshold})`",
        f"- **Official Selection Criterion (`best.pt`):** lowest **unweighted** `val_loss` (`SmoothL1Loss(beta={config.smooth_l1_beta})`, equal axis weights `[1,1,1,1]`, multipliers `1.0/1.0`)",
        f"- **Best Epoch:** `{summary.get('best_epoch')}` (`best_val_loss={summary.get('best_val_loss')}`, optimizer updates to best: `{summary.get('optimizer_steps_to_best')}`, train batches/epoch: `{summary.get('batches_per_epoch')}`)",
        f"- **Epochs Completed:** `{summary.get('epochs_completed')}` / `{config.epochs}`",
        f"- **Total Training Time:** `{summary.get('total_time_s')} s`",
        f"- **Best Checkpoint SHA-256:** `{run_state.get('checkpoints', {}).get('best.pt', {}).get('sha256')}`",
        f"- **Last Checkpoint SHA-256:** `{run_state.get('checkpoints', {}).get('last.pt', {}).get('sha256')}`",
        "",
        "## Intended Use & Governance",
        "- Offline supervised Behavioral Cloning prototype trained exclusively on real FPV simulator demonstrations.",
        "- Holdout splits (`test`, `ood`) remain locked until E05-I7.",
        "- Offline metrics do NOT prove closed-loop autonomous flight capability.",
    ]
    if run_state.get("invalidation_reason"):
        lines.extend([
            "",
            "## INVALIDATION WARNING",
            f"- This run was marked **INVALID** and **NOT PROMOTABLE**: `{run_state['invalidation_reason']}`",
        ])
    return "\n".join(lines) + "\n"


@dataclass
class TrainingResult:
    run_id: str
    status: str
    promotable: bool
    model_dir: Path
    experiment_dir: Path
    best_checkpoint_path: Path | None
    last_checkpoint_path: Path | None
    best_epoch: int | None
    best_val_loss: float | None
    epochs_completed: int
    total_time_s: float
    history: list[dict[str, Any]]
    run_state: dict[str, Any]


def generate_default_run_id(config: BCTrainingConfig) -> str:
    ts = time.strftime("%Y%m%d-%H%M%S", time.gmtime())
    tag = "overfit" if config.overfit_subset_size else config.regime
    return f"{ts}_{tag}_seed{config.seed}"


def load_checkpoint(checkpoint_path: Path, map_location: str | torch.device = "cpu") -> dict[str, Any]:
    """Load a BC checkpoint dictionary safely."""
    ckpt = torch.load(Path(checkpoint_path), map_location=map_location, weights_only=False)
    if not isinstance(ckpt, dict) or "model_state_dict" not in ckpt or "model_config" not in ckpt:
        raise ValueError(f"Malformed BC checkpoint: {checkpoint_path}")
    representation = ActionRepresentation(
        ckpt["model_config"].get("action_representation", ActionRepresentation.PHYSICAL)
    )
    if "action_contract" in ckpt or representation != ActionRepresentation.PHYSICAL:
        if ckpt.get("action_contract") != representation.metadata():
            raise ValueError(f"Inconsistent checkpoint action representation: {checkpoint_path}")
    return ckpt


def get_checkpoint_inference_contract(ckpt: Mapping[str, Any]) -> dict[str, Any]:
    """Return the unambiguous public inference contract for both legacy and new checkpoints.

    Guarantees (MEDIUM-1):
    - After `model, ckpt = load_model_from_checkpoint(path)`, `model(x)` ALWAYS returns
      commands in the PHYSICAL space: throttle in `[0, 1]`, yaw/pitch/roll in `[-1, 1]`.
    - For `V5-A` and `V5-B`, `CompactCNN.forward()` already applies the inverse mapping
      (`decode`) internally; consumers MUST NOT decode throttle a second time.
    """
    model_cfg = ckpt.get("model_config") or {}
    inf_cfg = ckpt.get("inference_config") or {}
    representation = ActionRepresentation(
        model_cfg.get("action_representation", ActionRepresentation.PHYSICAL)
    )
    rep_meta = representation.metadata()
    internal_activations = {
        "throttle": rep_meta["throttle_activation"],
        "yaw": "tanh",
        "pitch": "tanh",
        "roll": "tanh",
    }
    return {
        "architecture": str(ckpt.get("model_class") or model_cfg.get("architecture") or inf_cfg.get("architecture") or "unknown"),
        "sequence_length": int(ckpt.get("sequence_length") or inf_cfg.get("sequence_length") or 1),
        "public_output_space": "physical",
        "forward_returns_physical": True,
        "apply_external_throttle_decode": False,
        "target_order": list(TARGET_ORDER),
        "target_ranges": {k: list(v) for k, v in TARGET_RANGES.items()},
        "internal_representation": representation.value,
        "internal_throttle_space": "[0, 1]" if representation == ActionRepresentation.PHYSICAL else "[-1, 1]",
        "internal_throttle_activation": rep_meta["throttle_activation"],
        "internal_throttle_encode": rep_meta["throttle_encode"],
        "internal_throttle_decode": rep_meta["throttle_decode"],
        "internal_output_activations": internal_activations,
        "legacy_checkpoint_metadata": "public_output_space" not in inf_cfg,
    }


def load_model_from_checkpoint(
    checkpoint_path: Path,
    *,
    device: str | torch.device = "cpu",
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Reconstruct any registered BC architecture (BC-01..BC-05) and restore exact saved weights in eval mode.

    Public inference contract: the returned `model(x)` ALWAYS outputs PHYSICAL commands
    ordered `[throttle, yaw, pitch, roll]` with throttle in `[0, 1]` and yaw/pitch/roll in `[-1, 1]`.
    Never apply an external throttle decode after `model(x)`.
    """
    ckpt = load_checkpoint(checkpoint_path, map_location=device)
    model = build_model_from_config(ckpt["model_config"], load_pretrained=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()
    return model, ckpt


def train_bc_model(
    config: BCTrainingConfig,
    *,
    run_id: str | None = None,
    resume_from: Path | None = None,
    enable_ansi: bool = True,
    post_epoch_hook: Callable[[int, Path, Path], None] | None = None,
    max_train_batches: int | None = None,
    max_val_batches: int | None = None,
) -> TrainingResult:
    """Execute or resume a verified BC training run with full persistence and safety guards."""
    representation = getattr(config.model, "action_representation", ActionRepresentation.PHYSICAL)
    normalized = representation != ActionRepresentation.PHYSICAL
    resume_ckpt: dict[str, Any] | None = None
    if resume_from is not None:
        resume_path = Path(resume_from).resolve()
        resume_ckpt = load_checkpoint(resume_path, map_location="cpu")
        if resume_ckpt["model_config"].get("action_representation", ActionRepresentation.PHYSICAL) != representation:
            raise ValueError("Cannot resume with a different action representation.")
        # Check if previous run was invalidated — never resume an invalid run!
        prev_state_path = resume_path.parent / "run_state.json"
        if prev_state_path.is_file():
            prev_state = json.loads(prev_state_path.read_text(encoding="utf-8"))
            if prev_state.get("status") == "invalid":
                raise RunInvalidatedError(
                    f"Cannot resume invalidated run '{prev_state.get('run_id')}': "
                    f"{prev_state.get('invalidation_reason')}"
                )
        resolved_run_id = str(resume_ckpt["run_id"])
        if run_id is not None and run_id != resolved_run_id:
            raise ValueError(
                f"Cannot override run_id={run_id!r} when resuming run '{resolved_run_id}'."
            )
    else:
        resolved_run_id = run_id or generate_default_run_id(config)

    model_dir = Path(config.models_root).resolve() / config.experiment_id / resolved_run_id
    exp_dir = Path(config.experiments_root).resolve() / config.experiment_id / resolved_run_id

    if resume_from is None:
        if model_dir.exists():
            raise FileExistsError(f"Model run directory already exists and will not be overwritten: {model_dir}")
        if exp_dir.exists():
            raise FileExistsError(f"Experiment run directory already exists and will not be overwritten: {exp_dir}")
        model_dir.mkdir(parents=True, exist_ok=False)
        exp_dir.mkdir(parents=True, exist_ok=False)
        (exp_dir / "plots").mkdir(parents=True, exist_ok=False)
    else:
        model_dir.mkdir(parents=True, exist_ok=True)
        exp_dir.mkdir(parents=True, exist_ok=True)
        (exp_dir / "plots").mkdir(parents=True, exist_ok=True)

    device = resolve_device(config.device)
    use_amp = bool(config.amp and device.type == "cuda")
    hw_info = collect_hardware_info(device)
    set_deterministic_seed(config.seed)

    ui = TrainingTerminalUI(log_path=exp_dir / "train.log", enable_ansi=enable_ansi)

    stop_requested = False
    stop_signal_name: str | None = None
    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM)

    def _handle_stop(signum: int, _frame: Any) -> None:
        nonlocal stop_requested, stop_signal_name
        stop_requested = True
        stop_signal_name = signal.Signals(signum).name
        ui.set_status(
            f"[WARN] Received {stop_signal_name}; stopping cleanly and preserving last completed epoch checkpoint...",
            level="warn",
        )

    started_at_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    t_run_start = time.monotonic()

    run_state: dict[str, Any] = {
        "experiment_id": config.experiment_id,
        "experiment_name": config.experiment_name,
        "architecture": config.model.architecture,
        "sequence_length": config.sequence_length,
        "run_id": resolved_run_id,
        "regime": config.regime,
        "seed": config.seed,
        "status": "running",
        "promotable": False,
        "started_at_utc": started_at_utc,
        "updated_at_utc": started_at_utc,
        "finished_at_utc": None,
        "invalidation_reason": None,
        "failure_reason": None,
        "stop_signal": None,
        "resumed_from": str(resume_from) if resume_from is not None else None,
        "snapshot_id": None,
        "snapshot_manifest_digest": None,
        "model_dir": str(model_dir),
        "experiment_dir": str(exp_dir),
        "hardware": hw_info,
        "checkpoints": {},
        "diagnostic_checkpoints": {},
    }

    def _persist_run_state() -> None:
        run_state["updated_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        _atomic_write_json(model_dir / "run_state.json", run_state)
        _atomic_write_json(exp_dir / "run_state.json", run_state)

    _persist_run_state()

    snapshot_dir = Path(config.snapshot_dir).resolve()
    sessions_root = Path(config.sessions_root).resolve()

    history: list[dict[str, Any]] = []
    loss_contribution_history: list[dict[str, Any]] = []
    best_val_loss: float | None = None
    best_epoch: int | None = None
    best_diag_weighted_loss: float | None = None
    best_diag_weighted_epoch: int | None = None
    best_diag_active_mae: float | None = None
    best_diag_active_mae_epoch: int | None = None
    optimizer_steps_to_best: int | None = None
    batches_per_epoch: int | None = None
    epochs_without_improvement = 0
    global_step = 0
    optimizer_steps_attempted = 0
    optimizer_steps_skipped_amp = 0
    start_epoch = 1
    epochs_completed = 0
    interrupted_in_epoch: int | None = None
    resume_mode: str | None = None
    best_ckpt_path: Path | None = (model_dir / "best.pt") if (model_dir / "best.pt").is_file() else None
    last_ckpt_path: Path | None = (model_dir / "last.pt") if (model_dir / "last.pt").is_file() else None
    manifest_ref: dict[str, Any] | None = None
    arch_trace_ref: dict[str, Any] | None = None
    normalization_meta_ref: dict[str, Any] | None = None

    try:
        signal.signal(signal.SIGINT, _handle_stop)
        signal.signal(signal.SIGTERM, _handle_stop)

        with verified_snapshot_guard(snapshot_dir, sessions_root=sessions_root) as (manifest, check_runtime):
            if normalized and manifest["manifest_digest"] != V3_DIGEST:
                raise SnapshotIntegrityError("V5 requires the frozen V3 manifest.")
            manifest_ref = manifest
            run_state["snapshot_id"] = manifest["snapshot_id"]
            run_state["snapshot_manifest_digest"] = manifest["manifest_digest"]

            if resume_ckpt is not None:
                if resume_ckpt.get("snapshot_manifest_digest") != manifest["manifest_digest"]:
                    raise SnapshotIntegrityError(
                        "Cannot resume checkpoint on a different or modified snapshot "
                        f"({resume_ckpt.get('snapshot_manifest_digest')} != {manifest['manifest_digest']})."
                    )

            normalizer, normalization_meta = resolve_normalizer(
                config.normalization_policy,
                manifest["normalization"],
            )
            normalization_meta = {
                **normalization_meta,
                "snapshot_id": manifest["snapshot_id"],
                "exclude_train_sessions": list(config.exclude_train_sessions),
            }
            normalization_meta_ref = normalization_meta

            # Build datasets strictly from verified manifest (train + val only; NEVER test or ood).
            train_ds_full = BCDataset(
                snapshot_dir,
                split="train",
                sequence_length=config.sequence_length,
                normalize=True,
                normalizer=normalizer,
                verify_source_eligibility=False,
                manifest=manifest,
                exclude_sessions=config.exclude_train_sessions,
            )
            if len(train_ds_full) == 0:
                raise ValueError("Training dataset is empty after session filtering.")

            is_overfit_mode = config.overfit_subset_size is not None
            train_sampler_generator = torch.Generator()
            train_sampler_generator.manual_seed(config.seed)
            val_ds: BCDataset | None = None
            if is_overfit_mode:
                sub_n = min(int(config.overfit_subset_size), len(train_ds_full))  # type: ignore[arg-type]
                rng_sub = np.random.default_rng(config.seed)
                indices = sorted(rng_sub.choice(len(train_ds_full), size=sub_n, replace=False).tolist())
                train_source: Any = Subset(train_ds_full, indices)
                train_loader = DataLoader(
                    train_source,
                    batch_size=min(config.batch_size, sub_n),
                    shuffle=True,
                    num_workers=0,
                    pin_memory=False,
                    generator=train_sampler_generator,
                )
                val_loader: DataLoader | None = None
                train_sample_count = sub_n
                val_sample_count = 0
            else:
                train_loader = build_dataloader(
                    train_ds_full,
                    batch_size=config.batch_size,
                    num_workers=config.num_workers,
                    pin_memory=config.pin_memory,
                    seed=config.seed,
                    shuffle=True,
                    drop_last=False,
                    persistent_workers=config.persistent_workers,
                    generator=train_sampler_generator,
                )
                val_ds = BCDataset(
                    snapshot_dir,
                    split="val",
                    sequence_length=config.sequence_length,
                    normalize=True,
                    normalizer=normalizer,
                    verify_source_eligibility=False,
                    manifest=manifest,
                )
                val_loader = build_dataloader(
                    val_ds,
                    batch_size=config.batch_size,
                    num_workers=config.num_workers,
                    pin_memory=config.pin_memory,
                    seed=config.seed,
                    shuffle=False,
                    drop_last=False,
                    persistent_workers=config.persistent_workers,
                )
                train_sample_count = len(train_ds_full)
                val_sample_count = len(val_ds)

            # Build model via unified registry (skip pretrained download on resume because checkpoint has weights)
            model = build_model_from_config(
                config.model,
                load_pretrained=(resume_ckpt is None),
            ).to(device)
            arch_trace = model.trace_architecture(batch_size=1)
            arch_trace_ref = arch_trace
            pretrained_meta = (
                model.get_pretrained_metadata() if hasattr(model, "get_pretrained_metadata") else None
            )
            criterion = SmoothL1PerAxisLoss(
                beta=config.smooth_l1_beta,
                axis_weights=config.axis_weights,
                active_weight=config.active_weight,
                neutral_weight=config.neutral_weight,
                active_threshold=config.active_threshold,
            )

            # Analytical weight participation on real training targets (before model predictions)
            train_targets_arr = np.asarray(
                [[r["throttle"], r["yaw"], r["pitch"], r["roll"]] for r in (train_ds_full.get_sample_metadata(i) for i in range(len(train_ds_full)))],
                dtype=np.float64,
            )
            dataset_weighting_diag = compute_dataset_weighting_diagnostics(
                train_targets_arr,
                axis_weights=config.axis_weights,
                active_weight=config.active_weight,
                neutral_weight=config.neutral_weight,
                active_threshold=config.active_threshold,
            )
            _atomic_write_json(model_dir / "loss_weighting_diagnostics.json", dataset_weighting_diag)
            _atomic_write_json(exp_dir / "loss_weighting_diagnostics.json", dataset_weighting_diag)

            # Build AdamW optimizer over trainable parameters only (supporting differential backbone_lr)
            trainable_params = [p for p in model.parameters() if p.requires_grad]
            if not trainable_params:
                raise ValueError(f"Model '{config.model.architecture}' has zero trainable parameters.")
            if config.backbone_lr is not None and hasattr(model, "get_parameter_groups"):
                param_groups = model.get_parameter_groups(config.backbone_lr, config.lr)
                optimizer = torch.optim.AdamW(
                    param_groups,
                    lr=config.lr,
                    weight_decay=config.weight_decay,
                )
            else:
                optimizer = torch.optim.AdamW(
                    trainable_params,
                    lr=config.lr,
                    weight_decay=config.weight_decay,
                )
            scheduler: torch.optim.lr_scheduler.ReduceLROnPlateau | None = None
            if config.scheduler == "reduce_lr_on_plateau":
                scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
                    optimizer,
                    mode="min",
                    factor=config.lr_factor,
                    patience=config.lr_patience,
                    min_lr=config.min_lr,
                )
            scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

            # Restore full training state on resume
            if resume_ckpt is not None:
                model.load_state_dict(resume_ckpt["model_state_dict"])
                optimizer.load_state_dict(resume_ckpt["optimizer_state_dict"])
                if scheduler is not None and resume_ckpt.get("scheduler_state_dict") is not None:
                    scheduler.load_state_dict(resume_ckpt["scheduler_state_dict"])
                if resume_ckpt.get("scaler_state_dict") is not None:
                    scaler.load_state_dict(resume_ckpt["scaler_state_dict"])
                start_epoch = int(resume_ckpt["epoch"]) + 1
                epochs_completed = int(resume_ckpt["epoch"])
                global_step = int(resume_ckpt.get("global_step", 0))
                optimizer_steps_attempted = int(resume_ckpt.get("optimizer_steps_attempted", global_step))
                optimizer_steps_skipped_amp = int(resume_ckpt.get("optimizer_steps_skipped_amp", 0))
                best_val_loss = resume_ckpt.get("best_val_loss")
                best_epoch = resume_ckpt.get("best_epoch")
                best_diag_weighted_loss = resume_ckpt.get("best_diag_weighted_loss")
                best_diag_weighted_epoch = resume_ckpt.get("best_diag_weighted_epoch")
                best_diag_active_mae = resume_ckpt.get("best_diag_active_mae")
                best_diag_active_mae_epoch = resume_ckpt.get("best_diag_active_mae_epoch")
                optimizer_steps_to_best = resume_ckpt.get("optimizer_steps_to_best")
                epochs_without_improvement = int(resume_ckpt.get("epochs_without_improvement", 0))
                history = list(resume_ckpt.get("history", []))
                loss_contribution_history = list(resume_ckpt.get("loss_contribution_history", []))
                restored_rng = _restore_rng_state(
                    resume_ckpt.get("rng_state", {}),
                    device,
                    dataloader_generator=train_sampler_generator,
                )
                if restored_rng["dataloader_generator"]:
                    resume_mode = "exact_rng_state"
                else:
                    # Legacy checkpoint without persisted DataLoader generator state:
                    # seed deterministically by epoch to avoid repeating epoch-1 shuffle,
                    # without claiming bit-exact equivalence to an uninterrupted run.
                    train_sampler_generator.manual_seed(int(config.seed) + int(start_epoch))
                    resume_mode = "legacy_without_dataloader_rng"
                run_state["resume_mode"] = resume_mode
                if last_ckpt_path is not None and last_ckpt_path.is_file():
                    run_state["checkpoints"]["last.pt"] = {
                        "path": str(last_ckpt_path),
                        "bytes": last_ckpt_path.stat().st_size,
                        "sha256": sha256_file(last_ckpt_path),
                        "epoch": epochs_completed,
                    }
                if best_ckpt_path is not None and best_ckpt_path.is_file():
                    run_state["checkpoints"]["best.pt"] = {
                        "path": str(best_ckpt_path),
                        "bytes": best_ckpt_path.stat().st_size,
                        "sha256": sha256_file(best_ckpt_path),
                        "epoch": best_epoch,
                        "best_val_loss": best_val_loss,
                        "selection_criterion": "val_unweighted_loss",
                    }

            # Write immutable configuration / provenance metadata up front
            _atomic_write_json(model_dir / "model_config.json", arch_trace)
            _atomic_write_json(model_dir / "training_config.json", config.to_dict())
            _atomic_write_json(model_dir / "normalization.json", normalization_meta)
            _atomic_write_json(model_dir / "dataset_manifest.json", manifest)

            ui.start({
                "experiment_id": config.experiment_id,
                "architecture": config.model.architecture,
                "run_id": resolved_run_id,
                "regime": config.regime,
                "params": arch_trace["parameters"]["total"],
                "trainable_params": arch_trace["parameters"]["trainable"],
                "device_name": hw_info["device_name"],
                "seed": config.seed,
                "batch_size": config.batch_size,
                "grad_accum_steps": config.grad_accum_steps,
                "sequence_length": config.sequence_length,
                "amp": use_amp,
                "train_samples": train_sample_count,
                "val_samples": val_sample_count,
                "width": config.model.input_width,
                "height": config.model.input_height,
                "target_hz": int(manifest["config"]["sampling"]["target_hz"]),
                "overfit_subset_size": config.overfit_subset_size,
            })

            if resume_ckpt is not None:
                ui.set_status(
                    f"[INFO] Resuming from epoch {epochs_completed} (best_val_loss={best_val_loss}, best_epoch={best_epoch}, resume_mode={resume_mode}).",
                    level="info",
                    persist_line=True,
                )
                if resume_mode == "legacy_without_dataloader_rng":
                    ui.set_status(
                        "[WARN] Legacy checkpoint lacks saved DataLoader generator state; shuffle order on resume is deterministic per epoch but NOT guaranteed bit-exact to an uninterrupted run.",
                        level="warn",
                        persist_line=True,
                    )

            vram_total_gb = (
                (hw_info["vram_total_mib"] / 1024.0) if hw_info["vram_total_mib"] is not None else None
            )
            epoch_times: list[float] = [float(r["epoch_time_s"]) for r in history if r.get("epoch_time_s")]
            peak_vram_alloc_overall = 0.0
            peak_vram_res_overall = 0.0
            peak_ram_rss_mib = 0.0
            batches_per_epoch = (
                min(len(train_loader), max_train_batches)
                if max_train_batches is not None
                else len(train_loader)
            )

            for epoch in range(start_epoch, config.epochs + 1):
                if stop_requested:
                    break
                if device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(device)

                t_ep0 = time.monotonic()
                model.train()
                tr_weighted_err_total = 0.0
                tr_weight_total = 0.0
                tr_unweighted_loss_sum = 0.0
                tr_axis_sums = {ax: 0.0 for ax in TARGET_ORDER}
                tr_axis_w_sums = {ax: 0.0 for ax in TARGET_ORDER}
                tr_axis_we_sums = {ax: 0.0 for ax in TARGET_ORDER}
                tr_act_w_total = 0.0
                tr_neu_w_total = 0.0
                tr_act_we_total = 0.0
                tr_neu_we_total = 0.0
                tr_batch_mean_weights: list[float] = []
                tr_samples = 0
                total_batches = (
                    min(len(train_loader), max_train_batches)
                    if max_train_batches is not None
                    else len(train_loader)
                )

                head_grad_norms = None
                grad_accum = int(config.grad_accum_steps)
                accum_count = 0
                accum_window = min(grad_accum, max(total_batches, 1))
                optimizer.zero_grad(set_to_none=True)

                for b_idx, batch in enumerate(train_loader, start=1):
                    if max_train_batches is not None and b_idx > max_train_batches:
                        break
                    if accum_count == 0:
                        remaining_batches = total_batches - (b_idx - 1)
                        accum_window = min(grad_accum, max(remaining_batches, 1))

                    images = batch["image"].to(device, non_blocking=config.pin_memory)
                    targets = batch["target"].to(device, non_blocking=config.pin_memory)
                    bsz = int(images.shape[0])

                    with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                        preds = model.forward_represented(images) if normalized else model(images)
                        loss_det = criterion.compute_detailed(preds, representation.encode(targets), physical_targets=targets)
                        loss = loss_det["weighted_loss"]
                        unweighted_loss_b = loss_det["unweighted_loss"]
                        axis_losses = loss_det["per_axis_unweighted"]

                    if not torch.isfinite(preds).all() or not torch.isfinite(loss):
                        raise TrainingNumericalError(
                            f"Non-finite output or training loss at epoch {epoch}, batch {b_idx}: loss={loss.item()!r}"
                        )

                    scaled_loss = loss / float(accum_window) if accum_window > 1 else loss
                    scaler.scale(scaled_loss).backward()
                    accum_count += 1

                    if stop_requested:
                        optimizer.zero_grad(set_to_none=True)
                        interrupted_in_epoch = epoch
                        break

                    should_step = accum_count >= accum_window
                    if should_step:
                        scaler.unscale_(optimizer)

                        if config.grad_clip_norm is not None:
                            torch.nn.utils.clip_grad_norm_(trainable_params, config.grad_clip_norm)

                        # Verify finite gradients across all trainable parameters
                        for pname, param in model.named_parameters():
                            if param.grad is not None and not torch.isfinite(param.grad).all():
                                if use_amp:
                                    if scaler.get_scale() <= 1.0:
                                        raise TrainingNumericalError(
                                            f"Non-finite gradient in '{pname}' at epoch {epoch}, batch {b_idx} with scaler<=1."
                                        )
                                    break
                                raise TrainingNumericalError(
                                    f"Non-finite gradient in '{pname}' at epoch {epoch}, batch {b_idx}."
                                )

                        if normalized and head_grad_norms is None:
                            norms = model.head[-1].weight.grad.detach().norm(dim=1)
                            if torch.isfinite(norms).all():
                                head_grad_norms = dict(zip(TARGET_ORDER, norms.tolist()))
                        scale_before = scaler.get_scale() if use_amp else 1.0
                        optimizer_steps_attempted += 1
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad(set_to_none=True)
                        if use_amp and scaler.get_scale() < scale_before:
                            optimizer_steps_skipped_amp += 1
                        else:
                            global_step += 1
                        accum_count = 0

                    tr_weighted_err_total += float(loss_det["weighted_err_sum"])
                    tr_weight_total += float(loss_det["weight_sum"])
                    tr_unweighted_loss_sum += float(unweighted_loss_b.item()) * bsz
                    tr_batch_mean_weights.append(float(loss_det["batch_mean_weight"]))
                    tr_act_w_total += float(loss_det["active_weight_sum"])
                    tr_neu_w_total += float(loss_det["neutral_weight_sum"])
                    tr_act_we_total += float(loss_det["active_weighted_err_sum"])
                    tr_neu_we_total += float(loss_det["neutral_weighted_err_sum"])
                    for ax in TARGET_ORDER:
                        tr_axis_sums[ax] += float(axis_losses[ax].item()) * bsz
                        tr_axis_w_sums[ax] += float(loss_det["per_axis_weight_sum"][ax])
                        tr_axis_we_sums[ax] += float(loss_det["per_axis_weighted_err_sum"][ax])
                    tr_samples += bsz

                    elapsed_ep = max(time.monotonic() - t_ep0, 1e-6)
                    running_tr_loss = tr_weighted_err_total / max(tr_weight_total, 1e-12)
                    running_tr_axes = {ax: tr_axis_sums[ax] / max(tr_samples, 1) for ax in TARGET_ORDER}
                    throughput = tr_samples / elapsed_ep
                    vram_used_gb = (
                        torch.cuda.memory_allocated(device) / (1024**3)
                        if device.type == "cuda"
                        else None
                    )
                    avg_ep_s = (
                        (sum(epoch_times) / len(epoch_times))
                        if epoch_times
                        else (elapsed_ep / max(b_idx / max(total_batches, 1), 1e-3))
                    )
                    rem_this_ep = max(0.0, avg_ep_s - elapsed_ep)
                    eta_s = rem_this_ep + max(0, config.epochs - epoch) * avg_ep_s

                    display_lr = float(optimizer.param_groups[-1]["lr"])
                    ui.update_batch(
                        epoch=epoch,
                        total_epochs=config.epochs,
                        batch_idx=b_idx,
                        total_batches=total_batches,
                        train_loss=running_tr_loss,
                        best_val_loss=best_val_loss,
                        lr=display_lr,
                        vram_used_gb=vram_used_gb,
                        vram_total_gb=vram_total_gb,
                        throughput=throughput,
                        elapsed_s=time.monotonic() - t_run_start,
                        eta_s=eta_s,
                        early_stop_count=epochs_without_improvement,
                        early_stop_patience=config.early_stopping_patience,
                        train_axis_losses=running_tr_axes,
                    )
                    if stop_requested:
                        optimizer.zero_grad(set_to_none=True)
                        interrupted_in_epoch = epoch
                        break

                if stop_requested:
                    # Preserve the last consistent completed-epoch `last.pt` rather than
                    # overwriting it with partially updated mid-epoch weights (MEDIUM-2).
                    interrupted_in_epoch = interrupted_in_epoch or epoch
                    run_state["interrupted_in_epoch"] = interrupted_in_epoch
                    run_state["last_completed_epoch"] = epochs_completed
                    _persist_run_state()
                    break

                # Compute epoch training averages (both weighted objective and unweighted reference)
                train_weighted_loss_ep = tr_weighted_err_total / max(tr_weight_total, 1e-12)
                train_unweighted_loss_ep = tr_unweighted_loss_sum / max(tr_samples, 1)
                train_loss_ep = train_weighted_loss_ep
                train_axis_ep = {ax: tr_axis_sums[ax] / max(tr_samples, 1) for ax in TARGET_ORDER}

                ep_contrib_row = {
                    "epoch": epoch,
                    "train_weighted_loss": round(train_weighted_loss_ep, 6),
                    "train_unweighted_loss": round(train_unweighted_loss_ep, 6),
                    "weight_share_by_axis": {
                        ax: round(tr_axis_w_sums[ax] / max(tr_weight_total, 1e-12), 6) for ax in TARGET_ORDER
                    },
                    "first_finite_head_weight_gradient_l2": head_grad_norms,
                    "weighted_loss_share_by_axis": {
                        ax: round(tr_axis_we_sums[ax] / max(tr_weighted_err_total, 1e-12), 6)
                        if tr_weighted_err_total > 1e-12
                        else None
                        for ax in TARGET_ORDER
                    },
                    "active_weight_share": round(tr_act_w_total / max(tr_weight_total, 1e-12), 6),
                    "neutral_weight_share": round(tr_neu_w_total / max(tr_weight_total, 1e-12), 6),
                    "active_weighted_loss_share": (
                        round(tr_act_we_total / tr_weighted_err_total, 6) if tr_weighted_err_total > 1e-12 else None
                    ),
                    "neutral_weighted_loss_share": (
                        round(tr_neu_we_total / tr_weighted_err_total, 6) if tr_weighted_err_total > 1e-12 else None
                    ),
                    "batch_mean_weight_stats": {
                        "mean": round(float(np.mean(tr_batch_mean_weights)), 6) if tr_batch_mean_weights else None,
                        "std": round(float(np.std(tr_batch_mean_weights)), 6) if tr_batch_mean_weights else None,
                        "min": round(float(np.min(tr_batch_mean_weights)), 6) if tr_batch_mean_weights else None,
                        "max": round(float(np.max(tr_batch_mean_weights)), 6) if tr_batch_mean_weights else None,
                    },
                }

                # Validation pass (computes BOTH unweighted selection loss and weighted diagnostic loss + Active/Neutral MAE)
                val_normalized_sum = 0.0
                val_loss_ep: float | None = None
                val_weighted_loss_ep: float | None = None
                val_axis_ep: dict[str, float] | None = None
                val_active_mae_ep: float | None = None
                val_neutral_mae_ep: float | None = None
                if val_loader is not None and not stop_requested:
                    model.eval()
                    val_unweighted_sum = 0.0
                    val_weighted_err_total = 0.0
                    val_weight_total = 0.0
                    val_axis_sums = {ax: 0.0 for ax in TARGET_ORDER}
                    val_samples = 0
                    val_preds_ep: list[np.ndarray] = []
                    val_tgts_ep: list[np.ndarray] = []
                    with torch.no_grad():
                        for vb_idx, vbatch in enumerate(val_loader, start=1):
                            if max_val_batches is not None and vb_idx > max_val_batches:
                                break
                            v_img = vbatch["image"].to(device, non_blocking=config.pin_memory)
                            v_tgt = vbatch["target"].to(device, non_blocking=config.pin_memory)
                            vbsz = int(v_img.shape[0])
                            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                                if normalized:
                                    v_repr = model.forward_represented(v_img)
                                    diagnostic = torch.nn.functional.smooth_l1_loss(
                                        v_repr, representation.encode(v_tgt), beta=config.smooth_l1_beta
                                    )
                                    val_normalized_sum += diagnostic.item() * vbsz
                                    v_pred = representation.decode(v_repr)
                                else:
                                    v_pred = model(v_img)
                                v_det = criterion.compute_detailed(v_pred, v_tgt)
                                v_unw = v_det["unweighted_loss"]
                                v_w = v_det["weighted_loss"]
                                v_axes = v_det["per_axis_unweighted"]
                            if not torch.isfinite(v_pred).all() or not torch.isfinite(v_unw) or not torch.isfinite(v_w):
                                raise TrainingNumericalError(
                                    f"Non-finite validation output/loss at epoch {epoch}, batch {vb_idx}."
                                )
                            val_unweighted_sum += float(v_unw.item()) * vbsz
                            val_weighted_err_total += float(v_det["weighted_err_sum"])
                            val_weight_total += float(v_det["weight_sum"])
                            for ax in TARGET_ORDER:
                                val_axis_sums[ax] += float(v_axes[ax].item()) * vbsz
                            val_samples += vbsz
                            val_preds_ep.append(v_pred.detach().float().cpu().numpy())
                            val_tgts_ep.append(v_tgt.detach().float().cpu().numpy())

                    val_loss_ep = val_unweighted_sum / max(val_samples, 1)  # Official UNWEIGHTED selection metric!
                    val_weighted_loss_ep = val_weighted_err_total / max(val_weight_total, 1e-12)
                    val_axis_ep = {ax: val_axis_sums[ax] / max(val_samples, 1) for ax in TARGET_ORDER}

                    if val_preds_ep:
                        vp_all = np.vstack(val_preds_ep)
                        vt_all = np.vstack(val_tgts_ep)
                        act_maes: list[float] = []
                        neu_maes: list[float] = []
                        for ci, ax in enumerate(TARGET_ORDER):
                            c_ax = AXIS_CENTERS[ax]
                            abs_e = np.abs(vp_all[:, ci] - vt_all[:, ci])
                            a_mask = np.abs(vt_all[:, ci] - c_ax) > config.active_threshold
                            if np.any(a_mask):
                                act_maes.append(float(np.mean(abs_e[a_mask])))
                            if np.any(~a_mask):
                                neu_maes.append(float(np.mean(abs_e[~a_mask])))
                        val_active_mae_ep = float(np.mean(act_maes)) if act_maes else None
                        val_neutral_mae_ep = float(np.mean(neu_maes)) if neu_maes else None

                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                    peak_alloc_mib = torch.cuda.max_memory_allocated(device) / (1024**2)
                    peak_res_mib = torch.cuda.max_memory_reserved(device) / (1024**2)
                    peak_vram_alloc_overall = max(peak_vram_alloc_overall, peak_alloc_mib)
                    peak_vram_res_overall = max(peak_vram_res_overall, peak_res_mib)
                else:
                    peak_alloc_mib = None
                    peak_res_mib = None

                epoch_time_s = time.monotonic() - t_ep0
                epoch_times.append(epoch_time_s)
                samples_per_s = tr_samples / max(epoch_time_s, 1e-6)
                current_lr = float(optimizer.param_groups[-1]["lr"])
                # Linux ru_maxrss is in KiB
                peak_ram_rss_mib = max(peak_ram_rss_mib, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0)

                # Official monitor metric: UNWEIGHTED val_loss normally, train_loss in overfit-only mode
                monitored = val_loss_ep if val_loss_ep is not None else train_loss_ep
                is_best = False
                is_best_diag_weighted = False
                is_best_diag_active_mae = False
                if not stop_requested:
                    if best_val_loss is None or monitored < (best_val_loss - config.early_stopping_min_delta):
                        best_val_loss = monitored
                        best_epoch = epoch
                        optimizer_steps_to_best = global_step
                        epochs_without_improvement = 0
                        is_best = True
                    else:
                        epochs_without_improvement += 1

                    if val_weighted_loss_ep is not None and (
                        best_diag_weighted_loss is None or val_weighted_loss_ep < best_diag_weighted_loss
                    ):
                        best_diag_weighted_loss = val_weighted_loss_ep
                        best_diag_weighted_epoch = epoch
                        is_best_diag_weighted = True

                    if val_active_mae_ep is not None and (
                        best_diag_active_mae is None or val_active_mae_ep < best_diag_active_mae
                    ):
                        best_diag_active_mae = val_active_mae_ep
                        best_diag_active_mae_epoch = epoch
                        is_best_diag_active_mae = True

                    if scheduler is not None:
                        scheduler.step(monitored)

                    epochs_completed = epoch

                # Optional test/diagnostic hook before runtime snapshot check
                if post_epoch_hook is not None:
                    post_epoch_hook(epoch, model_dir, exp_dir)

                # Verify snapshot & source sessions remain intact every epoch
                check_runtime()

                row = {
                    "epoch": epoch,
                    "lr": current_lr,
                    "train_loss": round(train_loss_ep, 6),
                    "train_weighted_loss": round(train_weighted_loss_ep, 6),
                    "train_unweighted_loss": round(train_unweighted_loss_ep, 6),
                    "val_loss": round(val_loss_ep, 6) if val_loss_ep is not None else None,
                    "val_normalized_loss": round(val_normalized_sum / val_samples, 6) if normalized and val_loss_ep is not None else None,
                    "val_unweighted_loss": round(val_loss_ep, 6) if val_loss_ep is not None else None,
                    "val_weighted_loss": round(val_weighted_loss_ep, 6) if val_weighted_loss_ep is not None else None,
                    "val_active_mae": round(val_active_mae_ep, 6) if val_active_mae_ep is not None else None,
                    "val_neutral_mae": round(val_neutral_mae_ep, 6) if val_neutral_mae_ep is not None else None,
                    "train_loss_throttle": round(train_axis_ep["throttle"], 6),
                    "train_loss_yaw": round(train_axis_ep["yaw"], 6),
                    "train_loss_pitch": round(train_axis_ep["pitch"], 6),
                    "train_loss_roll": round(train_axis_ep["roll"], 6),
                    "val_loss_throttle": round(val_axis_ep["throttle"], 6) if val_axis_ep else None,
                    "val_loss_yaw": round(val_axis_ep["yaw"], 6) if val_axis_ep else None,
                    "val_loss_pitch": round(val_axis_ep["pitch"], 6) if val_axis_ep else None,
                    "val_loss_roll": round(val_axis_ep["roll"], 6) if val_axis_ep else None,
                    "best_val_loss": round(best_val_loss, 6) if best_val_loss is not None else None,
                    "is_best": bool(is_best),
                    "early_stop_counter": epochs_without_improvement,
                    "batches_this_epoch": total_batches,
                    "optimizer_steps_total": global_step,
                    "optimizer_steps_attempted": optimizer_steps_attempted,
                    "optimizer_steps_skipped_amp": optimizer_steps_skipped_amp,
                    "epoch_time_s": round(epoch_time_s, 3),
                    "train_samples_per_s": round(samples_per_s, 2),
                    "peak_ram_rss_mib": round(peak_ram_rss_mib, 2),
                    "peak_vram_allocated_mib": round(peak_alloc_mib, 2) if peak_alloc_mib is not None else None,
                    "peak_vram_reserved_mib": round(peak_res_mib, 2) if peak_res_mib is not None else None,
                }
                if not stop_requested:
                    history.append(row)
                    loss_contribution_history.append(ep_contrib_row)
                    _write_history_csv(exp_dir / "training_history.csv", history)
                    _atomic_write_json(exp_dir / "loss_contributions.json", loss_contribution_history)

                ckpt_payload: dict[str, Any] = {
                    "checkpoint_format_version": CHECKPOINT_FORMAT_VERSION,
                    "experiment_id": config.experiment_id,
                    "experiment_name": config.experiment_name,
                    "run_id": resolved_run_id,
                    "regime": config.regime,
                    "seed": config.seed,
                    "epoch": epochs_completed,
                    "global_step": global_step,
                    "optimizer_steps_attempted": optimizer_steps_attempted,
                    "optimizer_steps_skipped_amp": optimizer_steps_skipped_amp,
                    "model_class": config.model.architecture,
                    "model_version": str(getattr(config.model, "model_version", "1.0")),
                    "sequence_length": int(config.sequence_length),
                    "model_config": config.model.to_dict(),
                    "action_contract": representation.metadata(),
                    "pretrained_metadata": pretrained_meta,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "scheduler_state_dict": scheduler.state_dict() if scheduler is not None else None,
                    "scaler_state_dict": scaler.state_dict(),
                    "best_val_loss": best_val_loss,
                    "best_epoch": best_epoch,
                    "best_diag_weighted_loss": best_diag_weighted_loss,
                    "best_diag_weighted_epoch": best_diag_weighted_epoch,
                    "best_diag_active_mae": best_diag_active_mae,
                    "best_diag_active_mae_epoch": best_diag_active_mae_epoch,
                    "batches_per_epoch": batches_per_epoch,
                    "grad_accum_steps": config.grad_accum_steps,
                    "effective_batch_size": config.effective_batch_size,
                    "optimizer_steps_to_best": optimizer_steps_to_best,
                    "epochs_without_improvement": epochs_without_improvement,
                    "train_loss": train_loss_ep,
                    "train_weighted_loss": train_weighted_loss_ep,
                    "train_unweighted_loss": train_unweighted_loss_ep,
                    "val_loss": val_loss_ep,
                    "val_unweighted_loss": val_loss_ep,
                    "val_weighted_loss": val_weighted_loss_ep,
                    "val_active_mae": val_active_mae_ep,
                    "val_neutral_mae": val_neutral_mae_ep,
                    "train_axis_losses": train_axis_ep,
                    "val_axis_losses": val_axis_ep,
                    "normalization": normalization_meta,
                    "snapshot_id": manifest["snapshot_id"],
                    "snapshot_manifest_digest": manifest["manifest_digest"],
                    "dataset_manifest_summary": {
                        "snapshot_id": manifest["snapshot_id"],
                        "manifest_digest": manifest["manifest_digest"],
                        "target_hz": int(manifest["config"]["sampling"]["target_hz"]),
                        "train_samples": train_sample_count,
                        "val_samples": val_sample_count,
                    },
                    "training_config": config.to_dict(),
                    "inference_config": {
                        "architecture": config.model.architecture,
                        "input_shape": list(get_model_input_shape(model, batch_size=1)),
                        "sequence_length": int(config.sequence_length),
                        "target_hz": int(manifest["config"]["sampling"]["target_hz"]),
                        "normalization": normalization_meta,
                        "target_order": list(TARGET_ORDER),
                        "target_ranges": {k: list(v) for k, v in TARGET_RANGES.items()},
                        "public_output_space": "physical",
                        "forward_returns_physical": True,
                        "apply_external_throttle_decode": False,
                        "action_contract": representation.metadata(),
                        "internal_output_activations": {
                            "throttle": representation.metadata()["throttle_activation"],
                            "yaw": "tanh",
                            "pitch": "tanh",
                            "roll": "tanh",
                        },
                        "output_activations": {
                            "throttle": representation.metadata()["throttle_activation"],
                            "yaw": "tanh",
                            "pitch": "tanh",
                            "roll": "tanh",
                        },
                    },
                    "history": history,
                    "loss_contribution_history": loss_contribution_history,
                    "rng_state": _capture_rng_state(device, dataloader_generator=train_sampler_generator),
                }

                if not stop_requested:
                    last_ckpt_path = model_dir / "last.pt"
                    _atomic_torch_save(last_ckpt_path, ckpt_payload)
                    run_state["checkpoints"]["last.pt"] = {
                        "path": str(last_ckpt_path),
                        "bytes": last_ckpt_path.stat().st_size,
                        "sha256": sha256_file(last_ckpt_path),
                        "epoch": epochs_completed,
                    }

                if is_best:
                    best_ckpt_path = model_dir / "best.pt"
                    _atomic_torch_save(best_ckpt_path, ckpt_payload)
                    run_state["checkpoints"]["best.pt"] = {
                        "path": str(best_ckpt_path),
                        "bytes": best_ckpt_path.stat().st_size,
                        "sha256": sha256_file(best_ckpt_path),
                        "epoch": best_epoch,
                        "best_val_loss": best_val_loss,
                        "selection_criterion": "val_unweighted_loss",
                    }

                # Explicitly separated diagnostic-only checkpoints (NEVER auto-selected as best.pt)
                if config.save_diagnostic_checkpoints and val_loader is not None and not stop_requested:
                    if is_best_diag_weighted:
                        diag_w_path = model_dir / "diagnostic_best_weighted_loss.pt"
                        diag_w_payload = {
                            **ckpt_payload,
                            "diagnostic_only": True,
                            "auto_selected": False,
                            "selection_criterion": "val_weighted_loss_diagnostic_only",
                        }
                        _atomic_torch_save(diag_w_path, diag_w_payload)
                        run_state["diagnostic_checkpoints"]["diagnostic_best_weighted_loss.pt"] = {
                            "path": str(diag_w_path),
                            "bytes": diag_w_path.stat().st_size,
                            "sha256": sha256_file(diag_w_path),
                            "epoch": best_diag_weighted_epoch,
                            "val_weighted_loss": best_diag_weighted_loss,
                            "diagnostic_only": True,
                            "auto_selected": False,
                        }
                    if is_best_diag_active_mae:
                        diag_a_path = model_dir / "diagnostic_best_active_mae.pt"
                        diag_a_payload = {
                            **ckpt_payload,
                            "diagnostic_only": True,
                            "auto_selected": False,
                            "selection_criterion": "val_active_mae_diagnostic_only",
                        }
                        _atomic_torch_save(diag_a_path, diag_a_payload)
                        run_state["diagnostic_checkpoints"]["diagnostic_best_active_mae.pt"] = {
                            "path": str(diag_a_path),
                            "bytes": diag_a_path.stat().st_size,
                            "sha256": sha256_file(diag_a_path),
                            "epoch": best_diag_active_mae_epoch,
                            "val_active_mae": best_diag_active_mae,
                            "diagnostic_only": True,
                            "auto_selected": False,
                        }

                _persist_run_state()

                ui.log_epoch(
                    epoch=epoch,
                    total_epochs=config.epochs,
                    train_loss=train_loss_ep,
                    val_loss=val_loss_ep,
                    val_axis_losses=val_axis_ep,
                    train_axis_losses=train_axis_ep,
                    lr=current_lr,
                    best_val_loss=best_val_loss,
                    is_best=is_best,
                    early_stop_count=epochs_without_improvement,
                    early_stop_patience=config.early_stopping_patience,
                    epoch_time_s=epoch_time_s,
                    samples_per_s=samples_per_s,
                    vram_used_gb=(peak_alloc_mib / 1024.0) if peak_alloc_mib is not None else None,
                )

                if stop_requested:
                    break

                if (
                    config.early_stopping_patience > 0
                    and epochs_without_improvement >= config.early_stopping_patience
                ):
                    ui.set_status(
                        f"[INFO] Early stopping triggered at epoch {epoch:03d} "
                        f"(no improvement for {config.early_stopping_patience} epochs; best epoch={best_epoch}).",
                        level="warn",
                        persist_line=True,
                    )
                    break

        # Final verification passed on exit of `verified_snapshot_guard`!
        total_time_s = round(time.monotonic() - t_run_start, 3)
        final_status = "interrupted" if stop_requested else "completed"
        promotable = (final_status == "completed") and (not is_overfit_mode)

        run_state["status"] = final_status
        run_state["promotable"] = promotable
        run_state["stop_signal"] = stop_signal_name
        run_state["finished_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        run_state["timing"] = {
            "total_time_s": total_time_s,
            "epochs_completed": epochs_completed,
            "batches_per_epoch": batches_per_epoch,
            "optimizer_steps_total": global_step,
            "optimizer_steps_attempted": optimizer_steps_attempted,
            "optimizer_steps_skipped_amp": optimizer_steps_skipped_amp,
            "optimizer_steps_to_best": optimizer_steps_to_best,
            "mean_epoch_time_s": round(sum(epoch_times) / len(epoch_times), 3) if epoch_times else None,
            "peak_ram_rss_mib": round(peak_ram_rss_mib, 2),
            "peak_vram_allocated_mib": round(peak_vram_alloc_overall, 2) if device.type == "cuda" else None,
            "peak_vram_reserved_mib": round(peak_vram_res_overall, 2) if device.type == "cuda" else None,
        }
        _persist_run_state()

        summary_payload: dict[str, Any] = {
            "experiment_id": config.experiment_id,
            "experiment_name": config.experiment_name,
            "architecture": config.model.architecture,
            "sequence_length": config.sequence_length,
            "run_id": resolved_run_id,
            "regime": config.regime,
            "seed": config.seed,
            "status": final_status,
            "promotable": promotable,
            "overfit_mode": is_overfit_mode,
            "snapshot_id": manifest_ref["snapshot_id"],
            "snapshot_manifest_digest": manifest_ref["manifest_digest"],
            "normalization_policy": config.normalization_policy,
            "batch_size": config.batch_size,
            "grad_accum_steps": config.grad_accum_steps,
            "effective_batch_size": config.effective_batch_size,
            "lr": config.lr,
            "backbone_lr": config.backbone_lr,
            "train_sessions": list(train_ds_full.sessions_included),
            "exclude_train_sessions": list(config.exclude_train_sessions),
            "val_sessions": list(val_ds.sessions_included) if val_ds is not None else [],
            "train_samples": train_sample_count,
            "val_samples": val_sample_count,
            "batches_per_epoch": batches_per_epoch,
            "optimizer_steps_total": global_step,
            "optimizer_steps_attempted": optimizer_steps_attempted,
            "optimizer_steps_skipped_amp": optimizer_steps_skipped_amp,
            "optimizer_steps_to_best": optimizer_steps_to_best,
            "epochs_requested": config.epochs,
            "epochs_completed": epochs_completed,
            "best_epoch": best_epoch,
            "best_val_loss": round(best_val_loss, 6) if best_val_loss is not None else None,
            "selection_criterion": "val_unweighted_loss",
            "best_diag_weighted_epoch": best_diag_weighted_epoch,
            "best_diag_weighted_loss": round(best_diag_weighted_loss, 6) if best_diag_weighted_loss is not None else None,
            "best_diag_active_mae_epoch": best_diag_active_mae_epoch,
            "best_diag_active_mae": round(best_diag_active_mae, 6) if best_diag_active_mae is not None else None,
            "loss_weighting_config": {
                "axis_weights": {ax: float(w) for ax, w in zip(TARGET_ORDER, config.axis_weights)},
                "active_weight": float(config.active_weight),
                "neutral_weight": float(config.neutral_weight),
                "active_threshold": float(config.active_threshold),
                "is_weighted_loss": config.is_weighted_loss,
            },
            "loss_weighting_diagnostics": dataset_weighting_diag,
            "final_train_loss": history[-1]["train_loss"] if history else None,
            "final_train_weighted_loss": history[-1].get("train_weighted_loss") if history else None,
            "final_train_unweighted_loss": history[-1].get("train_unweighted_loss") if history else None,
            "final_val_loss": history[-1]["val_loss"] if history else None,
            "final_val_weighted_loss": history[-1].get("val_weighted_loss") if history else None,
            "final_val_active_mae": history[-1].get("val_active_mae") if history else None,
            "final_val_neutral_mae": history[-1].get("val_neutral_mae") if history else None,
            "diagnostic_checkpoints": run_state["diagnostic_checkpoints"],
            "early_stopped": bool(
                not stop_requested
                and config.early_stopping_patience > 0
                and epochs_without_improvement >= config.early_stopping_patience
            ),
            "total_time_s": total_time_s,
            "peak_ram_rss_mib": round(peak_ram_rss_mib, 2),
            "peak_vram_allocated_mib": round(peak_vram_alloc_overall, 2) if device.type == "cuda" else None,
            "peak_vram_reserved_mib": round(peak_vram_res_overall, 2) if device.type == "cuda" else None,
            "parameters": arch_trace_ref["parameters"],
            "pretrained_metadata": arch_trace_ref.get("pretrained_metadata"),
            "checkpoints": run_state["checkpoints"],
            "hardware": hw_info,
        }
        _atomic_write_json(model_dir / "metrics.json", summary_payload)
        (model_dir / "model_card.md").write_text(
            build_model_card_md(
                run_id=resolved_run_id,
                config=config,
                manifest=manifest_ref,
                arch_trace=arch_trace_ref,
                run_state=run_state,
                summary=summary_payload,
                normalization_meta=normalization_meta_ref,
            ),
            encoding="utf-8",
        )

        if stop_requested:
            resume_hint = (
                f"Resume with: .venv/bin/python scripts/train_bc.py --config <config> --resume {last_ckpt_path}"
                if last_ckpt_path is not None
                else "No completed epoch checkpoint was written before interruption."
            )
            ui.set_status(
                f"[WARN] Training interrupted cleanly ({stop_signal_name}, last_completed_epoch={epochs_completed}). {resume_hint}",
                level="warn",
                persist_line=True,
            )
        else:
            best_val_str = f"{best_val_loss:.6f}" if best_val_loss is not None else "N/A"
            ui.set_status(
                f"[OK] Training finished ({epochs_completed} epochs in {total_time_s:.1f}s). "
                f"Best epoch: {best_epoch} (val_loss={best_val_str}).",
                level="ok",
                persist_line=True,
            )

        return TrainingResult(
            run_id=resolved_run_id,
            status=final_status,
            promotable=promotable,
            model_dir=model_dir,
            experiment_dir=exp_dir,
            best_checkpoint_path=best_ckpt_path,
            last_checkpoint_path=last_ckpt_path,
            best_epoch=best_epoch,
            best_val_loss=best_val_loss,
            epochs_completed=epochs_completed,
            total_time_s=total_time_s,
            history=history,
            run_state=run_state,
        )

    except (SnapshotIntegrityError, SnapshotStaleOrRevokedError) as exc:
        run_state["status"] = "invalid"
        run_state["promotable"] = False
        run_state["invalidation_reason"] = str(exc)
        run_state["finished_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        _persist_run_state()
        _atomic_write_json(
            model_dir / "metrics.json",
            {
                "experiment_id": config.experiment_id,
                "run_id": resolved_run_id,
                "status": "invalid",
                "promotable": False,
                "invalidation_reason": str(exc),
                "checkpoints": run_state["checkpoints"],
            },
        )
        if manifest_ref is not None and arch_trace_ref is not None:
            (model_dir / "model_card.md").write_text(
                build_model_card_md(
                    run_id=resolved_run_id,
                    config=config,
                    manifest=manifest_ref,
                    arch_trace=arch_trace_ref,
                    run_state=run_state,
                    summary={
                        "best_epoch": best_epoch,
                        "best_val_loss": best_val_loss,
                        "epochs_completed": epochs_completed,
                        "total_time_s": round(time.monotonic() - t_run_start, 3),
                    },
                ),
                encoding="utf-8",
            )
        ui.set_status(
            f"[INVALID] Snapshot verification failed — run marked INVALID and NOT PROMOTABLE: {exc}",
            level="error",
            persist_line=True,
        )
        raise RunInvalidatedError(str(exc)) from exc

    except TrainingNumericalError as exc:
        run_state["status"] = "failed"
        run_state["promotable"] = False
        run_state["failure_reason"] = str(exc)
        run_state["finished_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        _persist_run_state()
        ui.set_status(f"[ERROR] Training failed (numerical): {exc}", level="error", persist_line=True)
        raise

    except BaseException as exc:
        run_state["status"] = "failed"
        run_state["promotable"] = False
        run_state["failure_reason"] = f"{type(exc).__name__}: {exc}"
        run_state["finished_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        _persist_run_state()
        ui.set_status(f"[ERROR] Training aborted: {type(exc).__name__}: {exc}", level="error", persist_line=True)
        raise

    finally:
        signal.signal(signal.SIGINT, prev_sigint)
        signal.signal(signal.SIGTERM, prev_sigterm)
        ui.close()


__all__ = [
    "CHECKPOINT_FORMAT_VERSION",
    "HISTORY_CSV_COLUMNS",
    "RunInvalidatedError",
    "TrainingNumericalError",
    "TrainingResult",
    "collect_hardware_info",
    "generate_default_run_id",
    "get_checkpoint_inference_contract",
    "load_checkpoint",
    "load_model_from_checkpoint",
    "resolve_device",
    "set_deterministic_seed",
    "sha256_file",
    "train_bc_model",
]
