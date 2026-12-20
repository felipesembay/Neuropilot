"""Reproducible PyTorch DataLoader construction for Behavioral Cloning."""

from __future__ import annotations

from pathlib import Path
import random
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from neuropilot.bc.config import ACTIVE_SPLITS, BCExperimentConfig
from neuropilot.bc.dataset import BCDataset
from neuropilot.bc.snapshot import load_and_verify_snapshot


def _make_worker_init_fn(base_seed: int):
    def _init_worker(worker_id: int) -> None:
        worker_seed = (base_seed + worker_id) % (2**32)
        random.seed(worker_seed)
        np.random.seed(worker_seed)
        torch.manual_seed(worker_seed)

    return _init_worker


def build_dataloader(
    dataset: BCDataset,
    *,
    batch_size: int = 64,
    num_workers: int = 0,
    pin_memory: bool = False,
    seed: int = 42,
    shuffle: bool | None = None,
    drop_last: bool = False,
    persistent_workers: bool = False,
    generator: torch.Generator | None = None,
) -> DataLoader:
    """Create a deterministic PyTorch DataLoader enforcing train-only shuffling."""
    is_train = dataset.split == "train"
    effective_shuffle = is_train if shuffle is None else bool(shuffle)
    if not is_train and effective_shuffle:
        raise ValueError(
            f"Shuffling is forbidden for split '{dataset.split}' (val, test, and ood must keep deterministic order)."
        )

    if generator is None:
        sampler_generator = torch.Generator()
        sampler_generator.manual_seed(seed)
    else:
        sampler_generator = generator

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=effective_shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=drop_last if is_train else False,
        generator=sampler_generator if effective_shuffle else None,
        worker_init_fn=_make_worker_init_fn(seed) if num_workers > 0 else None,
        persistent_workers=bool(persistent_workers and num_workers > 0),
    )


def build_dataloaders(
    snapshot_dir: Path,
    config: BCExperimentConfig,
    *,
    sequence_length: int | None = None,
    target_hz: int | None = None,
    batch_size: int | None = None,
    num_workers: int | None = None,
    pin_memory: bool | None = None,
    normalize: bool = True,
    sessions_root: Path | None = None,
    verify_source_eligibility: bool = True,
) -> tuple[dict[str, DataLoader], dict[str, Any]]:
    """Verify snapshot once and return DataLoaders for all populated active splits."""
    manifest = load_and_verify_snapshot(
        snapshot_dir,
        sessions_root=sessions_root or Path(config.sessions_root),
        verify_source_eligibility=verify_source_eligibility,
    )
    seq_len = config.sampling.sequence_length if sequence_length is None else sequence_length
    bs = config.dataloader.batch_size if batch_size is None else batch_size
    nw = config.dataloader.num_workers if num_workers is None else num_workers
    pm = config.dataloader.pin_memory if pin_memory is None else pin_memory

    loaders: dict[str, DataLoader] = {}
    for split in ACTIVE_SPLITS:
        if not any(s["split"] == split for s in manifest["sessions"]):
            continue
        ds = BCDataset(
            snapshot_dir,
            split=split,
            sequence_length=seq_len,
            target_hz=target_hz,
            normalize=normalize,
            verify_source_eligibility=False,  # already verified once above
            manifest=manifest,
        )
        loaders[split] = build_dataloader(
            ds,
            batch_size=bs,
            num_workers=nw,
            pin_memory=pm,
            seed=config.seed,
            shuffle=config.dataloader.shuffle_train if split == "train" else False,
            drop_last=config.dataloader.drop_last_train if split == "train" else False,
        )
    return loaders, manifest
