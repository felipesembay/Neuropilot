#!/usr/bin/env python3
"""Benchmark decoding approaches and PyTorch DataLoader performance for BC (E05-I2)."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import torch  # noqa: E402

from neuropilot.bc.config import load_config  # noqa: E402
from neuropilot.bc.dataloader import build_dataloader  # noqa: E402
from neuropilot.bc.dataset import BCDataset  # noqa: E402
from neuropilot.bc.snapshot import (  # noqa: E402
    decode_selected_frames_rgb24,
    load_and_verify_snapshot,
    prepare_snapshot,
)


def read_rss_mib() -> dict[str, float]:
    out: dict[str, float] = {}
    try:
        for line in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if line.startswith(("VmRSS:", "VmHWM:")):
                k, v = line.split(":", 1)
                kb = int(v.strip().split()[0])
                out[k] = round(kb / 1024.0, 2)
    except OSError:
        pass
    return out


def benchmark_decoding_approaches(
    session_dir: Path,
    *,
    width: int = 224,
    height: int = 126,
    on_demand_samples: int = 32,
) -> dict[str, Any]:
    """Compare sequential FFmpeg decode, on-demand per-frame FFmpeg seek, and derived mmap cache."""
    video_path = session_dir / "session.mp4"
    ftable = pq.read_table(session_dir / "frames.parquet", columns=["frame_id", "pts_ns"])
    total_frames = ftable.num_rows
    pts_ns = ftable["pts_ns"].to_pylist()
    # Select every 3rd frame (~20 Hz)
    selected = list(range(0, total_frames, 3))

    # 1. Sequential FFmpeg RGB24 decode
    t0 = time.monotonic()
    arr = decode_selected_frames_rgb24(
        video_path, selected, expected_total_frames=total_frames, width=width, height=height
    )
    seq_s = time.monotonic() - t0

    # 2. On-demand per-frame FFmpeg seek (subset of `on_demand_samples` frames)
    step = max(1, len(selected) // on_demand_samples)
    probe_fids = [selected[i] for i in range(0, len(selected), step)][:on_demand_samples]
    frame_bytes = width * height * 3
    t1 = time.monotonic()
    for fid in probe_fids:
        ts_s = pts_ns[fid] / 1e9
        cmd = [
            "ffmpeg", "-nostdin", "-v", "error", "-ss", f"{ts_s:.6f}",
            "-i", str(video_path), "-vf", f"scale={width}:{height}:flags=bilinear",
            "-fps_mode", "passthrough", "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ]
        proc = subprocess.run(cmd, capture_output=True, check=True)
        if len(proc.stdout) != frame_bytes:
            raise RuntimeError(f"Unexpected on-demand bytes for frame {fid}: {len(proc.stdout)}")
    ondemand_s = time.monotonic() - t1

    # 3. Derived .npy uint8 mmap random reads (full selected set)
    with tempfile.TemporaryDirectory(prefix="neuropilot_dec_bench_") as tmp:
        npy_path = Path(tmp) / "frames.npy"
        np.save(npy_path, arr, allow_pickle=False)
        npy_bytes = npy_path.stat().st_size
        rng = np.random.default_rng(42)
        order = rng.permutation(len(selected))
        mm = np.load(npy_path, mmap_mode="r")
        t2 = time.monotonic()
        checksum = 0
        for idx in order:
            checksum += int(mm[idx][0, 0, 0])
        mmap_s = time.monotonic() - t2
        del mm

    return {
        "session_id": session_dir.name,
        "resolution": f"{width}x{height}",
        "total_video_frames": total_frames,
        "selected_20hz_frames": len(selected),
        "sequential_ffmpeg_decode": {
            "elapsed_s": round(seq_s, 3),
            "decoded_total_fps": round(total_frames / seq_s, 1),
            "kept_samples_per_s": round(len(selected) / seq_s, 1),
        },
        "on_demand_ffmpeg_seek": {
            "probed_samples": len(probe_fids),
            "elapsed_s": round(ondemand_s, 3),
            "ms_per_sample": round(1000.0 * ondemand_s / len(probe_fids), 2),
            "samples_per_s": round(len(probe_fids) / ondemand_s, 1),
        },
        "derived_npy_mmap_random": {
            "samples": len(selected),
            "elapsed_s": round(mmap_s, 4),
            "samples_per_s": round(len(selected) / max(mmap_s, 1e-6), 1),
            "cache_mib": round(npy_bytes / (1024**2), 2),
        },
    }


def benchmark_loader_config(
    snapshot_dir: Path,
    manifest: dict[str, Any],
    *,
    split: str = "train",
    sequence_length: int = 1,
    batch_size: int = 64,
    num_workers: int = 4,
    pin_memory: bool = True,
    use_cuda: bool = True,
    use_amp_fp16: bool = True,
    max_batches: int | None = None,
) -> dict[str, Any]:
    """Measure time-to-first-batch, throughput, batch latency, RAM, and VRAM."""
    ds = BCDataset(
        snapshot_dir,
        split=split,
        sequence_length=sequence_length,
        normalize=True,
        verify_source_eligibility=False,
        manifest=manifest,
    )
    loader = build_dataloader(
        ds,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory and use_cuda,
        seed=42,
        shuffle=(split == "train"),
    )

    device = torch.device("cuda" if (use_cuda and torch.cuda.is_available()) else "cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    batch_latencies_ms: list[float] = []
    total_samples = 0
    first_batch_s = None
    t_epoch0 = time.monotonic()
    t_prev = t_epoch0

    for b_idx, batch in enumerate(loader):
        imgs = batch["image"].to(device, non_blocking=(pin_memory and device.type == "cuda"))
        tgts = batch["target"].to(device, non_blocking=(pin_memory and device.type == "cuda"))
        # Minimal GPU tensor consumption check (no neural model)
        if device.type == "cuda" and use_amp_fp16:
            with torch.amp.autocast("cuda", dtype=torch.float16):
                _ = imgs.mean() + tgts.mean()
        else:
            _ = imgs.mean() + tgts.mean()
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        now = time.monotonic()
        if first_batch_s is None:
            first_batch_s = now - t_epoch0
        batch_latencies_ms.append((now - t_prev) * 1000.0)
        t_prev = now
        total_samples += int(imgs.shape[0])
        if max_batches is not None and (b_idx + 1) >= max_batches:
            break

    total_s = time.monotonic() - t_epoch0
    s_lat = sorted(batch_latencies_ms)
    vram_alloc = round(torch.cuda.max_memory_allocated(device) / (1024**2), 2) if device.type == "cuda" else 0.0
    vram_res = round(torch.cuda.max_memory_reserved(device) / (1024**2), 2) if device.type == "cuda" else 0.0

    return {
        "split": split,
        "resolution": f"{ds.width}x{ds.height}",
        "sequence_length": sequence_length,
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": bool(pin_memory and device.type == "cuda"),
        "device": str(device),
        "amp_fp16": bool(use_amp_fp16 and device.type == "cuda"),
        "dataset_samples": len(ds),
        "processed_samples": total_samples,
        "batches": len(batch_latencies_ms),
        "time_to_first_batch_ms": round((first_batch_s or 0.0) * 1000.0, 2),
        "epoch_time_s": round(total_s, 3),
        "throughput_samples_per_s": round(total_samples / max(total_s, 1e-6), 1),
        "batch_latency_ms_mean": round(statistics.fmean(s_lat), 2) if s_lat else None,
        "batch_latency_ms_p50": round(s_lat[len(s_lat) // 2], 2) if s_lat else None,
        "batch_latency_ms_p95": round(s_lat[int(0.95 * (len(s_lat) - 1))], 2) if s_lat else None,
        "rss_mib": read_rss_mib(),
        "vram_peak_allocated_mib": vram_alloc,
        "vram_peak_reserved_mib": vram_res,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run E05-I2 decoding and DataLoader benchmarks.")
    parser.add_argument("--config", type=Path, default=REPO_ROOT / "configs" / "bc" / "experiment_v0.json")
    parser.add_argument("--snapshot-dir", type=Path, required=True, help="Verified 224x126 snapshot directory.")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path.")
    parser.add_argument("--skip-alt-resolutions", action="store_true", help="Skip temporary 160x90 and 320x180 builds.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    s_root = Path(cfg.sessions_root).resolve()
    manifest_224 = load_and_verify_snapshot(args.snapshot_dir, sessions_root=s_root)
    use_cuda = torch.cuda.is_available()

    print("[bench] 1/4 Comparing decoding approaches on 20261214-161027...", file=sys.stderr)
    decoding_cmp = benchmark_decoding_approaches(s_root / "20261214-161027", width=224, height=126)

    print("[bench] 2/4 Benchmarking batch_size, num_workers, pin_memory on 224x126 (T=1)...", file=sys.stderr)
    sweep_224: list[dict[str, Any]] = []
    # Batch size sweep at num_workers=4, pin_memory=True
    for bs in (16, 32, 64, 128):
        sweep_224.append(
            benchmark_loader_config(
                args.snapshot_dir, manifest_224, sequence_length=1, batch_size=bs, num_workers=4, pin_memory=True, use_cuda=use_cuda
            )
        )
    # num_workers sweep at batch_size=64, pin_memory=True
    for nw in (0, 2, 8):
        sweep_224.append(
            benchmark_loader_config(
                args.snapshot_dir, manifest_224, sequence_length=1, batch_size=64, num_workers=nw, pin_memory=True, use_cuda=use_cuda
            )
        )
    # pin_memory=False comparison at batch_size=64, num_workers=4
    sweep_224.append(
        benchmark_loader_config(
            args.snapshot_dir, manifest_224, sequence_length=1, batch_size=64, num_workers=4, pin_memory=False, use_cuda=use_cuda
        )
    )

    print("[bench] 3/4 Benchmarking sequence lengths T=4, 8, 16 on 224x126...", file=sys.stderr)
    seq_sweep: list[dict[str, Any]] = []
    for t_len, bs in ((4, 32), (4, 64), (8, 32), (16, 16), (16, 32)):
        seq_sweep.append(
            benchmark_loader_config(
                args.snapshot_dir, manifest_224, sequence_length=t_len, batch_size=bs, num_workers=4, pin_memory=True, use_cuda=use_cuda
            )
        )

    res_comparison: list[dict[str, Any]] = [
        {
            "resolution": "224x126",
            "snapshot_mib": round(manifest_224["total_snapshot_bytes"] / (1024**2), 2),
            "preparation_timings": manifest_224["preparation_timings"],
            "loader_b64_w4_t1": next(
                r for r in sweep_224 if r["batch_size"] == 64 and r["num_workers"] == 4 and r["pin_memory"] == use_cuda
            ),
            "loader_b32_w4_t4": next(r for r in seq_sweep if r["sequence_length"] == 4 and r["batch_size"] == 32),
        }
    ]

    if not args.skip_alt_resolutions:
        print("[bench] 4/4 Comparing 160x90 and 320x180 in temporary snapshots...", file=sys.stderr)
        with tempfile.TemporaryDirectory(prefix="neuropilot_res_bench_") as tmp:
            tmp_root = Path(tmp)
            for w, h in ((160, 90), (320, 180)):
                print(f"[bench]   Preparing temp snapshot {w}x{h}...", file=sys.stderr)
                alt_cfg = replace(cfg, preprocessing=replace(cfg.preprocessing, width=w, height=h))
                alt_dir = prepare_snapshot(alt_cfg, sessions_root=s_root, snapshots_root=tmp_root, overwrite=True)
                alt_man = load_and_verify_snapshot(alt_dir, sessions_root=s_root)
                r_t1 = benchmark_loader_config(
                    alt_dir, alt_man, sequence_length=1, batch_size=64, num_workers=4, pin_memory=True, use_cuda=use_cuda
                )
                r_t4 = benchmark_loader_config(
                    alt_dir, alt_man, sequence_length=4, batch_size=32, num_workers=4, pin_memory=True, use_cuda=use_cuda
                )
                res_comparison.append({
                    "resolution": f"{w}x{h}",
                    "snapshot_mib": round(alt_man["total_snapshot_bytes"] / (1024**2), 2),
                    "preparation_timings": alt_man["preparation_timings"],
                    "loader_b64_w4_t1": r_t1,
                    "loader_b32_w4_t4": r_t4,
                })

    result = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "torch_version": torch.__version__,
        "cuda_available": use_cuda,
        "cuda_device": torch.cuda.get_device_name(0) if use_cuda else None,
        "decoding_comparison": decoding_cmp,
        "sweep_224x126_T1": sweep_224,
        "sequence_sweep_224x126": seq_sweep,
        "resolution_comparison": res_comparison,
    }
    text = json.dumps(result, indent=2, ensure_ascii=False)
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(text + "\n", encoding="utf-8")
        print(f"[bench] Wrote benchmark JSON to {args.json_out}", file=sys.stderr)
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
