"""PyTorch Dataset backed by a verified, immutable Behavioral Cloning snapshot."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset

from neuropilot.bc.config import (
    ACTIVE_SPLITS,
    SUPPORTED_HZ,
    SUPPORTED_SEQ_LENGTHS,
    TARGET_ORDER,
    TARGET_RANGES,
)
from neuropilot.bc.sampling import build_causal_sequence_windows, select_segment_frame_indices
from neuropilot.bc.snapshot import load_and_verify_snapshot
from neuropilot.bc.transforms import RGBNormalizer, rgb_uint8_to_tensor


@dataclass(frozen=True)
class _RowRecord:
    session_id: str
    map_name: str
    segment_id: int
    frame_id: int
    local_frame_idx: int
    capture_ns: int
    pts_ns: int
    throttle: float
    yaw: float
    pitch: float
    roll: float


class BCDataset(Dataset):
    """PyTorch Dataset yielding single-frame `[3, H, W]` or causal sequence `[T, 3, H, W]` samples.

    Guarantees:
    - Verifies snapshot SHA-256 and source eligibility ONCE at construction (fail-closed).
    - Never crosses session or segment boundaries when constructing sequences (`T in {1, 4, 8, 16}`).
    - Target always corresponds to the final (most recent) frame in the sequence.
    - Target vector strictly preserves order `[throttle, yaw, pitch, roll]` without smoothing.
    - Lazy per-worker memory-mapped `.npy` handles for safe `num_workers > 0`.
    """

    def __init__(
        self,
        snapshot_dir: Path,
        *,
        split: str,
        sequence_length: int = 1,
        target_hz: int | None = None,
        normalize: bool = True,
        normalizer: RGBNormalizer | None = None,
        sessions_root: Path | None = None,
        verify_source_eligibility: bool = True,
        manifest: dict[str, Any] | None = None,
        exclude_sessions: Sequence[str] | None = None,
    ) -> None:
        if split not in ACTIVE_SPLITS:
            raise ValueError(f"split must be one of {ACTIVE_SPLITS}, got {split!r}.")
        if type(sequence_length) is not int or sequence_length not in SUPPORTED_SEQ_LENGTHS:
            raise ValueError(
                f"sequence_length must be one of {SUPPORTED_SEQ_LENGTHS}, got {sequence_length!r}."
            )

        self.snapshot_dir = Path(snapshot_dir).resolve()
        self.split = split
        self.sequence_length = sequence_length
        self.manifest = (
            manifest
            if manifest is not None
            else load_and_verify_snapshot(
                self.snapshot_dir,
                sessions_root=sessions_root,
                verify_source_eligibility=verify_source_eligibility,
            )
        )
        self.snapshot_hz = int(self.manifest["config"]["sampling"]["target_hz"])
        self.target_hz = self.snapshot_hz if target_hz is None else int(target_hz)
        if self.target_hz not in SUPPORTED_HZ:
            raise ValueError(f"Unsupported target_hz={self.target_hz}; expected {SUPPORTED_HZ}.")
        if self.target_hz > self.snapshot_hz:
            raise ValueError(
                f"Requested target_hz={self.target_hz} exceeds snapshot native rate {self.snapshot_hz} Hz."
            )

        self.width = int(self.manifest["config"]["preprocessing"]["width"])
        self.height = int(self.manifest["config"]["preprocessing"]["height"])
        if not normalize:
            self.normalizer = None
        elif normalizer is not None:
            self.normalizer = normalizer
        else:
            self.normalizer = RGBNormalizer.from_dict(self.manifest["normalization"])
        self.selection_rule = str(self.manifest["config"]["sampling"]["selection_rule"])
        self.exclude_sessions: frozenset[str] = frozenset(str(s) for s in (exclude_sessions or ()))

        self._session_files: dict[str, Path] = {
            s["session_id"]: self.snapshot_dir / s["snapshot_frame_file"]
            for s in self.manifest["sessions"]
            if s["split"] == split and s["session_id"] not in self.exclude_sessions
        }
        self.sessions_included: tuple[str, ...] = tuple(sorted(self._session_files.keys()))
        # Lazy per-process mmap cache (never pickled across DataLoader workers).
        self._mmaps: dict[str, np.ndarray] = {}

        self._rows: list[_RowRecord] = []
        self._windows: list[tuple[int, ...]] = []
        self._build_index()

    def _build_index(self) -> None:
        table = pq.read_table(self.snapshot_dir / "index.parquet")
        splits = table["split"].to_pylist()
        sids = table["session_id"].to_pylist()
        maps = table["map"].to_pylist()
        segs = table["segment_id"].to_pylist()
        fids = table["frame_id"].to_pylist()
        lidxs = table["local_frame_idx"].to_pylist()
        caps = table["capture_ns"].to_pylist()
        ptss = table["pts_ns"].to_pylist()
        thrs = table["throttle"].to_pylist()
        yaws = table["yaw"].to_pylist()
        pits = table["pitch"].to_pylist()
        rols = table["roll"].to_pylist()

        # Group rows by (session_id, segment_id) preserving deterministic order.
        grouped: dict[tuple[str, int], list[_RowRecord]] = {}
        for i, sp in enumerate(splits):
            if sp != self.split:
                continue
            sid = str(sids[i])
            if sid in self.exclude_sessions:
                continue
            rec = _RowRecord(
                session_id=sid,
                map_name=str(maps[i]),
                segment_id=int(segs[i]),
                frame_id=int(fids[i]),
                local_frame_idx=int(lidxs[i]),
                capture_ns=int(caps[i]),
                pts_ns=int(ptss[i]),
                throttle=float(thrs[i]),
                yaw=float(yaws[i]),
                pitch=float(pits[i]),
                roll=float(rols[i]),
            )
            grouped.setdefault((rec.session_id, rec.segment_id), []).append(rec)

        for key in sorted(grouped.keys()):
            seg_rows = grouped[key]
            seg_caps = [r.capture_ns for r in seg_rows]
            # Optional further deterministic subsampling when snapshot_hz > target_hz.
            if self.target_hz < self.snapshot_hz:
                kept = select_segment_frame_indices(
                    seg_caps,
                    self.target_hz,
                    selection_rule=self.selection_rule,
                )
                seg_rows = [seg_rows[j] for j in kept]
                seg_caps = [seg_caps[j] for j in kept]

            base = len(self._rows)
            self._rows.extend(seg_rows)
            row_indices = list(range(base, base + len(seg_rows)))
            windows = build_causal_sequence_windows(row_indices, seg_caps, self.sequence_length)
            self._windows.extend(windows)

    def get_sample_metadata(self, index: int) -> dict[str, Any]:
        """Return metadata and ground-truth target for sample `index` without reading image pixels."""
        row = self._rows[self._windows[index][-1]]
        return {
            "session_id": row.session_id,
            "map": row.map_name,
            "segment_id": row.segment_id,
            "frame_id": row.frame_id,
            "local_frame_idx": row.local_frame_idx,
            "capture_ns": row.capture_ns,
            "pts_ns": row.pts_ns,
            "throttle": row.throttle,
            "yaw": row.yaw,
            "pitch": row.pitch,
            "roll": row.roll,
        }

    def get_raw_rgb_frame(self, index: int) -> np.ndarray:
        """Return raw uint8 RGB frame `[H, W, 3]` for the target frame of sample `index`."""
        row = self._rows[self._windows[index][-1]]
        mmap = self._get_mmap(row.session_id)
        return np.array(mmap[row.local_frame_idx], copy=True)

    def _get_mmap(self, session_id: str) -> np.ndarray:
        arr = self._mmaps.get(session_id)
        if arr is None:
            arr = np.load(self._session_files[session_id], mmap_mode="r")
            self._mmaps[session_id] = arr
        return arr

    def __getstate__(self) -> dict[str, Any]:
        # Clear open mmap handles before pickling across worker processes.
        state = self.__dict__.copy()
        state["_mmaps"] = {}
        return state

    def __len__(self) -> int:
        return len(self._windows)

    def get_window_metadata(self, index: int) -> list[dict[str, Any]]:
        """Inspect exact frame metadata of sample `index` without decoding images."""
        win = self._windows[index]
        return [
            {
                "session_id": self._rows[r].session_id,
                "segment_id": self._rows[r].segment_id,
                "frame_id": self._rows[r].frame_id,
                "capture_ns": self._rows[r].capture_ns,
                "pts_ns": self._rows[r].pts_ns,
            }
            for r in win
        ]

    def __getitem__(self, index: int) -> dict[str, Any]:
        win = self._windows[index]
        last_row = self._rows[win[-1]]
        mmap = self._get_mmap(last_row.session_id)

        if self.sequence_length == 1:
            raw_rgb = mmap[last_row.local_frame_idx]
        else:
            local_indices = [self._rows[r].local_frame_idx for r in win]
            raw_rgb = np.stack([mmap[idx] for idx in local_indices], axis=0)

        image = rgb_uint8_to_tensor(raw_rgb, self.normalizer)
        target = torch.tensor(
            [last_row.throttle, last_row.yaw, last_row.pitch, last_row.roll],
            dtype=torch.float32,
        )
        return {
            "image": image,
            "target": target,
            "throttle": torch.tensor(last_row.throttle, dtype=torch.float32),
            "yaw": torch.tensor(last_row.yaw, dtype=torch.float32),
            "pitch": torch.tensor(last_row.pitch, dtype=torch.float32),
            "roll": torch.tensor(last_row.roll, dtype=torch.float32),
            "session_id": last_row.session_id,
            "frame_id": last_row.frame_id,
            "capture_ns": last_row.capture_ns,
            "pts_ns": last_row.pts_ns,
            "segment_id": last_row.segment_id,
        }


__all__ = ["BCDataset", "TARGET_ORDER", "TARGET_RANGES"]
