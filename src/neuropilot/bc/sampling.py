"""Deterministic real-timestamp sampling and causal sequence construction.

Rules:
- Always uses real CLOCK_MONOTONIC `capture_ns` timestamps (never `frame_id / FPS`).
- Strictly preserves chronological order and never duplicates frames artificially.
- Sequences contain ONLY present and past observations; target belongs to the final frame.
- Never crosses cuts, sessions, or discontinuous segments; no synthetic padding in v0.
"""

from __future__ import annotations

from typing import Sequence

from neuropilot.bc.config import SUPPORTED_HZ, SUPPORTED_SEQ_LENGTHS

NS_PER_SECOND = 1_000_000_000
HALF_60HZ_PERIOD_NS = round(NS_PER_SECOND / 120.0)  # 8,333,333 ns (half nominal 60 Hz frame)


def select_segment_frame_indices(
    capture_ns: Sequence[int],
    target_hz: int,
    *,
    selection_rule: str = "nearest_grid_half_60hz_tolerance",
) -> list[int]:
    """Select deterministic frame indices within a single continuous segment using `capture_ns`.

    Parameters
    ----------
    capture_ns:
        Strictly increasing CLOCK_MONOTONIC timestamps (ns) for one continuous eligible segment.
    target_hz:
        Target sampling frequency in `{60, 30, 20, 15, 10}`.
    selection_rule:
        - `"nearest_grid_half_60hz_tolerance"` (default): keeps index 0 and thereafter keeps the
          earliest frame `i` whose elapsed time from the last kept frame is at least
          `round(1e9 / target_hz) - round(1e9 / 120)` ns (for `target_hz == 60`, keeps all frames).
          This prevents 60 Hz capture jitter (~16.65 ms vs 16.667 ms) from dropping nominal 30/20/15/10 Hz steps.
        - `"strict_min_dt"`: keeps index 0 and thereafter keeps `i` only when
          `capture_ns[i] - capture_ns[last] >= round(1e9 / target_hz)`.

    Returns
    -------
    list[int]
        Strictly increasing local indices into `capture_ns`.
    """
    if type(target_hz) is not int or target_hz not in SUPPORTED_HZ:
        raise ValueError(f"Unsupported target_hz={target_hz!r}; expected one of {SUPPORTED_HZ}.")
    if selection_rule not in ("nearest_grid_half_60hz_tolerance", "strict_min_dt"):
        raise ValueError(f"Unsupported selection_rule={selection_rule!r}.")

    n = len(capture_ns)
    if n == 0:
        return []

    # Verify strictly increasing real timestamps inside the segment.
    for i in range(1, n):
        if capture_ns[i] <= capture_ns[i - 1]:
            raise ValueError(
                f"Non-increasing capture_ns inside continuous segment at index {i}: "
                f"{capture_ns[i]} <= {capture_ns[i - 1]}"
            )

    if target_hz == 60 and selection_rule == "nearest_grid_half_60hz_tolerance":
        return list(range(n))

    target_period_ns = round(NS_PER_SECOND / target_hz)
    min_dt_ns = (
        target_period_ns
        if selection_rule == "strict_min_dt"
        else max(1, target_period_ns - HALF_60HZ_PERIOD_NS)
    )

    kept = [0]
    last_ts = capture_ns[0]
    for i in range(1, n):
        if capture_ns[i] - last_ts >= min_dt_ns:
            kept.append(i)
            last_ts = capture_ns[i]
    return kept


def build_causal_sequence_windows(
    segment_row_indices: Sequence[int],
    capture_ns: Sequence[int],
    sequence_length: int,
) -> list[tuple[int, ...]]:
    """Build strictly causal sliding windows of length `T` within a single continuous segment.

    Each returned tuple `(idx_{t-T+1}, ..., idx_t)` references ONLY past and present observations.
    The supervised target is ALWAYS associated with the final element `idx_t`.
    Segments shorter than `sequence_length` yield no windows (no synthetic padding).
    """
    if type(sequence_length) is not int or sequence_length not in SUPPORTED_SEQ_LENGTHS:
        raise ValueError(
            f"Unsupported sequence_length={sequence_length!r}; expected one of {SUPPORTED_SEQ_LENGTHS}."
        )
    if len(segment_row_indices) != len(capture_ns):
        raise ValueError("segment_row_indices and capture_ns must have the same length.")

    n = len(segment_row_indices)
    if n < sequence_length:
        return []

    for i in range(1, n):
        if capture_ns[i] <= capture_ns[i - 1]:
            raise ValueError(
                f"Non-increasing capture_ns in sequence builder at pos {i}: "
                f"{capture_ns[i]} <= {capture_ns[i - 1]}"
            )

    windows: list[tuple[int, ...]] = []
    for end in range(sequence_length - 1, n):
        start = end - sequence_length + 1
        win = tuple(segment_row_indices[start : end + 1])
        windows.append(win)
    return windows


def count_effective_samples(
    segments_capture_ns: Sequence[Sequence[int]],
    *,
    frequencies_hz: Sequence[int] = SUPPORTED_HZ,
    sequence_lengths: Sequence[int] = SUPPORTED_SEQ_LENGTHS,
    selection_rule: str = "nearest_grid_half_60hz_tolerance",
) -> dict[str, dict[str, int]]:
    """Compute exact effective sample counts across frequencies and sequence lengths."""
    table: dict[str, dict[str, int]] = {}
    for hz in frequencies_hz:
        sampled_per_seg = [
            select_segment_frame_indices(seg_ts, hz, selection_rule=selection_rule)
            for seg_ts in segments_capture_ns
        ]
        row: dict[str, int] = {}
        for seq_len in sequence_lengths:
            total = sum(max(0, len(indices) - seq_len + 1) for indices in sampled_per_seg)
            row[f"T={seq_len}"] = total
        table[f"{hz}Hz"] = row
    return table
