"""Batch-size-1 inference latency and resource benchmark for all BC architectures (E05-I4..I6).

Measures with batch_size = 1:
- CPU RGB->Tensor preprocessing
- CPU -> GPU (H2D) transfer
- Pure inference: CPU FP32, GPU FP32, GPU AMP FP16
- GPU -> CPU (D2H) transfer
- Isolated end-to-end pipeline (Preprocess + H2D + GPU inference + D2H)
- P50, P95, P99, mean, std, FPS
- Host RAM RSS (MiB), VRAM allocated/reserved (MiB)
- Parameters (total, trainable), MACs/FLOPs, FP32 weights size, checkpoint size

For temporal recurrent models (BC-04 GRU, BC-05 LSTM):
- Primarily benchmarks full T-frame window `[1, T, 3, 126, 224]` without persistent state.
- Optionally benchmarks sliding-window visual feature caching (encode 1 new frame + run RNN over
  T cached embeddings) ONLY alongside a strict FP32 numerical equivalence check against full-window
  inference.
"""

from __future__ import annotations

import json
from pathlib import Path
import resource
import time
from typing import Any

import numpy as np
import torch

from neuropilot.bc.models.cnn import CompactCNN, CompactCNNConfig
from neuropilot.bc.models.registry import (
    build_model_from_config,
    get_model_input_shape,
    get_model_sequence_length,
)
from neuropilot.bc.training.config import load_training_config
from neuropilot.bc.training.trainer import collect_hardware_info, load_model_from_checkpoint, sha256_file
from neuropilot.bc.transforms import IMAGENET_NORMALIZER, RGBNormalizer, rgb_uint8_to_tensor

CONTROL_FREQ_HZ = 20.0
DECISION_BUDGET_MS = 1000.0 / CONTROL_FREQ_HZ  # 50.0 ms at 20 Hz


def _latency_stats(samples_ms: list[float]) -> dict[str, float]:
    arr = np.asarray(samples_ms, dtype=np.float64)
    p50, p95, p99 = np.percentile(arr, [50, 95, 99])
    mean_ms = float(np.mean(arr))
    return {
        "iterations": int(arr.size),
        "mean_ms": round(mean_ms, 4),
        "std_ms": round(float(np.std(arr)), 4),
        "min_ms": round(float(np.min(arr)), 4),
        "p50_ms": round(float(p50), 4),
        "p95_ms": round(float(p95), 4),
        "p99_ms": round(float(p99), 4),
        "max_ms": round(float(np.max(arr)), 4),
        "fps_from_mean": round(1000.0 / max(mean_ms, 1e-9), 2),
        "fps_from_p50": round(1000.0 / max(float(p50), 1e-9), 2),
    }


def _bench_pure_inference(
    model: torch.nn.Module,
    *,
    input_shape: tuple[int, ...],
    device: torch.device,
    use_amp_fp16: bool,
    warmup: int,
    iterations: int,
) -> dict[str, Any]:
    model_dev = model.to(device).eval()
    x = torch.randn(*input_shape, dtype=torch.float32, device=device)

    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)

    with torch.no_grad():
        for _ in range(warmup):
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(use_amp_fp16 and device.type == "cuda")):
                _ = model_dev(x)
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        times_ms: list[float] = []
        for _ in range(iterations):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter_ns()
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(use_amp_fp16 and device.type == "cuda")):
                out = model_dev(x)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t1 = time.perf_counter_ns()
            times_ms.append((t1 - t0) / 1e6)

    vram_alloc_mib = (
        round(torch.cuda.max_memory_allocated(device) / (1024**2), 3) if device.type == "cuda" else None
    )
    vram_res_mib = (
        round(torch.cuda.max_memory_reserved(device) / (1024**2), 3) if device.type == "cuda" else None
    )
    return {
        "device": str(device),
        "amp_fp16": bool(use_amp_fp16 and device.type == "cuda"),
        "output_shape": list(out.shape),
        "output_dtype": str(out.dtype),
        "peak_vram_allocated_mib": vram_alloc_mib,
        "peak_vram_reserved_mib": vram_res_mib,
        **_latency_stats(times_ms),
    }


def _bench_cached_visual_features(
    model: torch.nn.Module,
    *,
    input_shape: tuple[int, ...],
    device: torch.device,
    use_amp_fp16: bool,
    warmup: int,
    iterations: int,
) -> dict[str, Any] | None:
    """Benchmark sliding-window visual feature cache for temporal models + verify FP32 equivalence."""
    if not (hasattr(model, "encode_frames") and hasattr(model, "forward_from_embeddings")):
        return None
    if len(input_shape) != 5:
        return None
    _, seq_len, ch, h, w = input_shape

    model_dev = model.to(device).eval()
    seq_x = torch.randn(1, seq_len, ch, h, w, dtype=torch.float32, device=device)

    # Strict FP32 numerical equivalence check: full window vs cached previous T-1 + encoded last frame
    with torch.no_grad():
        full_out = model_dev(seq_x)
        prev_embs = model_dev.encode_frames(seq_x[0, :-1])  # (T-1, D)
        last_emb = model_dev.encode_frames(seq_x[0, -1:])   # (1, D)
        cached_seq = torch.cat([prev_embs, last_emb], dim=0).unsqueeze(0)  # (1, T, D)
        cached_out = model_dev.forward_from_embeddings(cached_seq)
        max_abs_diff = float(torch.max(torch.abs(full_out - cached_out)).item())
    equiv_passed = bool(max_abs_diff < 1e-5)

    new_frame = seq_x[0, -1:]  # (1, 3, H, W)
    ring_prev = prev_embs.clone()

    with torch.no_grad():
        for _ in range(min(warmup, 20)):
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(use_amp_fp16 and device.type == "cuda")):
                e_new = model_dev.encode_frames(new_frame)
                seq_e = torch.cat([ring_prev, e_new], dim=0).unsqueeze(0)
                _ = model_dev.forward_from_embeddings(seq_e)
        if device.type == "cuda":
            torch.cuda.synchronize(device)

        times_ms: list[float] = []
        for _ in range(iterations):
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t0 = time.perf_counter_ns()
            with torch.amp.autocast("cuda", dtype=torch.float16, enabled=(use_amp_fp16 and device.type == "cuda")):
                e_new = model_dev.encode_frames(new_frame)
                seq_e = torch.cat([ring_prev, e_new], dim=0).unsqueeze(0)
                _ = model_dev.forward_from_embeddings(seq_e)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            t1 = time.perf_counter_ns()
            times_ms.append((t1 - t0) / 1e6)

    return {
        "mode": "cached_visual_features_sliding_window",
        "device": str(device),
        "amp_fp16": bool(use_amp_fp16 and device.type == "cuda"),
        "sequence_length": int(seq_len),
        "numerical_equivalence_fp32_max_abs_diff": max_abs_diff,
        "numerical_equivalence_passed": equiv_passed,
        **_latency_stats(times_ms),
    }


def run_inference_benchmark(
    *,
    checkpoint_path: Path | None = None,
    config_path: Path | None = None,
    architecture: str | None = None,
    sequence_length: int | None = None,
    warmup: int = 30,
    iterations: int = 200,
    run_cpu: bool = True,
    run_gpu: bool = True,
    benchmark_feature_cache: bool = True,
) -> dict[str, Any]:
    """Benchmark batch_size=1 preprocessing, H2D, CPU FP32, GPU FP32, GPU AMP FP16, D2H, and E2E."""
    ckpt_info: dict[str, Any] | None = None
    normalizer = RGBNormalizer(mean=(0.562217, 0.652098, 0.680809), std=(0.269816, 0.173881, 0.233058))

    if checkpoint_path is not None:
        cp = Path(checkpoint_path).resolve()
        model, ckpt = load_model_from_checkpoint(cp, device="cpu")
        if ckpt.get("normalization"):
            normalizer = RGBNormalizer.from_dict(ckpt["normalization"])
        ckpt_info = {
            "path": str(cp),
            "bytes": cp.stat().st_size,
            "mib": round(cp.stat().st_size / (1024**2), 3),
            "sha256": sha256_file(cp),
            "run_id": ckpt.get("run_id"),
            "experiment_id": ckpt.get("experiment_id"),
            "epoch": ckpt.get("epoch"),
        }
    elif config_path is not None:
        tcfg = load_training_config(Path(config_path))
        model = build_model_from_config(tcfg.model, load_pretrained=False).eval()
        if getattr(tcfg.model, "pretrained", False):
            normalizer = IMAGENET_NORMALIZER
    elif architecture is not None:
        mcfg: dict[str, Any] = {"architecture": architecture}
        if sequence_length is not None:
            mcfg["sequence_length"] = int(sequence_length)
        model = build_model_from_config(mcfg, load_pretrained=False).eval()
        if getattr(model.config, "pretrained", False):
            normalizer = IMAGENET_NORMALIZER
    else:
        model = CompactCNN(CompactCNNConfig()).eval()

    arch_trace = model.trace_architecture(batch_size=1)
    cfg = model.config
    seq_len = get_model_sequence_length(model)
    input_shape = get_model_input_shape(model, batch_size=1)

    # 1. Measure RGB uint8 -> normalized float32 tensor preprocessing (CPU, batch=1)
    rng = np.random.default_rng(42)
    if seq_len == 1:
        dummy_rgb = rng.integers(0, 256, size=(cfg.input_height, cfg.input_width, 3), dtype=np.uint8)
    else:
        dummy_rgb = rng.integers(0, 256, size=(seq_len, cfg.input_height, cfg.input_width, 3), dtype=np.uint8)

    for _ in range(min(warmup, 20)):
        _ = rgb_uint8_to_tensor(dummy_rgb, normalizer).unsqueeze(0)
    prep_times: list[float] = []
    for _ in range(iterations):
        t0 = time.perf_counter_ns()
        tensor_cpu = rgb_uint8_to_tensor(dummy_rgb, normalizer).unsqueeze(0)
        t1 = time.perf_counter_ns()
        prep_times.append((t1 - t0) / 1e6)
    preprocessing_stats = _latency_stats(prep_times)

    modes: dict[str, Any] = {}
    h2d_stats: dict[str, Any] | None = None
    d2h_stats: dict[str, Any] | None = None
    e2e_gpu_fp16_stats: dict[str, Any] | None = None
    e2e_gpu_fp32_stats: dict[str, Any] | None = None
    cached_feature_bench: dict[str, Any] | None = None

    # 2. CPU FP32 pure inference
    if run_cpu:
        modes["cpu_fp32"] = _bench_pure_inference(
            model,
            input_shape=input_shape,
            device=torch.device("cpu"),
            use_amp_fp16=False,
            warmup=min(warmup, 15),
            iterations=iterations,
        )

    # 3. GPU H2D, GPU FP32, GPU AMP FP16, D2H, End-to-End, and optional cached-feature streaming
    cuda_avail = torch.cuda.is_available()
    if run_gpu and cuda_avail:
        gpu = torch.device("cuda:0")
        # Pure H2D transfer
        for _ in range(min(warmup, 20)):
            _ = tensor_cpu.to(gpu)
        torch.cuda.synchronize(gpu)
        h2d_times: list[float] = []
        for _ in range(iterations):
            torch.cuda.synchronize(gpu)
            t0 = time.perf_counter_ns()
            _ = tensor_cpu.to(gpu)
            torch.cuda.synchronize(gpu)
            t1 = time.perf_counter_ns()
            h2d_times.append((t1 - t0) / 1e6)
        h2d_stats = _latency_stats(h2d_times)

        modes["gpu_fp32"] = _bench_pure_inference(
            model,
            input_shape=input_shape,
            device=gpu,
            use_amp_fp16=False,
            warmup=warmup,
            iterations=iterations,
        )
        modes["gpu_amp_fp16"] = _bench_pure_inference(
            model,
            input_shape=input_shape,
            device=gpu,
            use_amp_fp16=True,
            warmup=warmup,
            iterations=iterations,
        )

        # Pure D2H transfer for output tensor [1, 4]
        out_gpu = torch.zeros(1, 4, dtype=torch.float32, device=gpu)
        for _ in range(min(warmup, 20)):
            _ = out_gpu.cpu()
        torch.cuda.synchronize(gpu)
        d2h_times: list[float] = []
        for _ in range(iterations):
            torch.cuda.synchronize(gpu)
            t0 = time.perf_counter_ns()
            _ = out_gpu.cpu()
            torch.cuda.synchronize(gpu)
            t1 = time.perf_counter_ns()
            d2h_times.append((t1 - t0) / 1e6)
        d2h_stats = _latency_stats(d2h_times)

        # End-to-end decision step (preprocess + H2D + GPU AMP FP16 forward + D2H)
        model_gpu = model.to(gpu).eval()
        with torch.no_grad():
            for _ in range(min(warmup, 20)):
                t_in = rgb_uint8_to_tensor(dummy_rgb, normalizer).unsqueeze(0).to(gpu)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=True):
                    _ = model_gpu(t_in).cpu()
            torch.cuda.synchronize(gpu)
            e2e_fp16_times: list[float] = []
            for _ in range(iterations):
                t0 = time.perf_counter_ns()
                t_in = rgb_uint8_to_tensor(dummy_rgb, normalizer).unsqueeze(0).to(gpu)
                with torch.amp.autocast("cuda", dtype=torch.float16, enabled=True):
                    _ = model_gpu(t_in).cpu()
                torch.cuda.synchronize(gpu)
                t1 = time.perf_counter_ns()
                e2e_fp16_times.append((t1 - t0) / 1e6)
            e2e_gpu_fp16_stats = _latency_stats(e2e_fp16_times)

            # End-to-end GPU FP32
            for _ in range(min(warmup, 10)):
                t_in = rgb_uint8_to_tensor(dummy_rgb, normalizer).unsqueeze(0).to(gpu)
                _ = model_gpu(t_in).cpu()
            torch.cuda.synchronize(gpu)
            e2e_fp32_times: list[float] = []
            for _ in range(iterations):
                t0 = time.perf_counter_ns()
                t_in = rgb_uint8_to_tensor(dummy_rgb, normalizer).unsqueeze(0).to(gpu)
                _ = model_gpu(t_in).cpu()
                torch.cuda.synchronize(gpu)
                t1 = time.perf_counter_ns()
                e2e_fp32_times.append((t1 - t0) / 1e6)
            e2e_gpu_fp32_stats = _latency_stats(e2e_fp32_times)

        if benchmark_feature_cache and seq_len > 1:
            cached_feature_bench = _bench_cached_visual_features(
                model,
                input_shape=input_shape,
                device=gpu,
                use_amp_fp16=True,
                warmup=warmup,
                iterations=iterations,
            )

    ram_rss_mib = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0, 2)
    hw_dev = torch.device("cuda:0") if cuda_avail else torch.device("cpu")
    return {
        "benchmark_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "batch_size": 1,
        "sequence_length": int(seq_len),
        "input_shape": list(input_shape),
        "reference_control_hz": CONTROL_FREQ_HZ,
        "decision_budget_ms": DECISION_BUDGET_MS,
        "checkpoint": ckpt_info,
        "model_architecture": {
            "architecture": cfg.architecture,
            "sequence_length": int(seq_len),
            "parameters": arch_trace["parameters"],
            "mmacs_per_sample": arch_trace["mmacs_per_sample"],
            "mflops_per_sample": arch_trace["mflops_per_sample"],
            "fp32_weights_mib": arch_trace["fp32_weights_mib"],
        },
        "hardware": collect_hardware_info(hw_dev),
        "host_peak_ram_rss_mib": ram_rss_mib,
        "preprocessing_cpu": preprocessing_stats,
        "transfer_h2d_gpu": h2d_stats,
        "transfer_d2h_gpu": d2h_stats,
        "inference_pure": modes,
        "end_to_end_preprocess_h2d_gpu_amp_fp16_d2h": e2e_gpu_fp16_stats,
        "end_to_end_preprocess_h2d_gpu_fp32_d2h": e2e_gpu_fp32_stats,
        "cached_visual_feature_benchmark": cached_feature_bench,
        "caveat": (
            "A referencia de 20 Hz implica orcamento total de 50 ms por decisao. "
            "A latencia isolada do modelo nao comprova viabilidade em tempo real em loop fechado, "
            "pois o simulador, captura X11, redimensionamento, injecao uinput e jitter do sistema operacional "
            "tambem consomem parte desse orcamento."
        ),
    }


def format_benchmark_md(bench: dict[str, Any]) -> str:
    ma = bench["model_architecture"]
    hw = bench["hardware"]
    arch = ma["architecture"]
    seq_len = int(bench.get("sequence_length", 1))
    ckpt = bench.get("checkpoint")
    ckpt_str = f"`{ckpt['mib']} MiB` (`{Path(ckpt['path']).name}`)" if ckpt else "`N/A (sem checkpoint)`"
    lines = [
        f"# {arch} (T={seq_len}) — Benchmark de Inferência (`batch_size = 1`)",
        "",
        f"- **Data (UTC):** `{bench['benchmark_at_utc']}`",
        f"- **Hardware:** `{hw['device_name']}` (VRAM total: `{hw['vram_total_mib']} MiB`, PyTorch `{hw['torch']}`, CUDA `{hw['cuda_runtime']}`)",
        f"- **Entrada:** `{bench['input_shape']}` (RGB `224x126`, `T={seq_len}`)",
        f"- **Parâmetros:** `{ma['parameters']['total']:,}` (treináveis: `{ma['parameters']['trainable']:,}`) | **Pesos FP32:** `{ma['fp32_weights_mib']} MiB` | **Checkpoint:** {ckpt_str}",
        f"- **Custo (por inferência):** `{ma['mmacs_per_sample']} MMACs` (`{ma['mflops_per_sample']} MFLOPs`) | **RAM RSS Pico:** `{bench.get('host_peak_ram_rss_mib')} MiB`",
        f"- **Orçamento de referência (20 Hz):** `{bench['decision_budget_ms']:.1f} ms` por decisão",
        "",
        "| Estágio / Modo | P50 (ms) | P95 (ms) | P99 (ms) | Média (ms) | FPS (P50) | VRAM Pico Aloc./Res. (MiB) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    prep = bench["preprocessing_cpu"]
    lines.append(
        f"| Pré-processamento RGB→Tensor (CPU) | {prep['p50_ms']:.3f} | {prep['p95_ms']:.3f} | "
        f"{prep['p99_ms']:.3f} | {prep['mean_ms']:.3f} | {prep['fps_from_p50']:.1f} | — |"
    )
    h2d = bench.get("transfer_h2d_gpu")
    if h2d:
        lines.append(
            f"| Transferência CPU→GPU (H2D) | {h2d['p50_ms']:.3f} | {h2d['p95_ms']:.3f} | "
            f"{h2d['p99_ms']:.3f} | {h2d['mean_ms']:.3f} | {h2d['fps_from_p50']:.1f} | — |"
        )
    for key, label in (
        ("cpu_fp32", "Inferência pura — CPU FP32"),
        ("gpu_fp32", "Inferência pura — GPU FP32"),
        ("gpu_amp_fp16", "Inferência pura — GPU AMP FP16"),
    ):
        m = bench["inference_pure"].get(key)
        if not m:
            continue
        vram = (
            f"{m['peak_vram_allocated_mib']:.1f} / {m['peak_vram_reserved_mib']:.1f}"
            if m["peak_vram_allocated_mib"] is not None
            else "CPU"
        )
        lines.append(
            f"| {label} | {m['p50_ms']:.3f} | {m['p95_ms']:.3f} | {m['p99_ms']:.3f} | "
            f"{m['mean_ms']:.3f} | {m['fps_from_p50']:.1f} | {vram} |"
        )
    d2h = bench.get("transfer_d2h_gpu")
    if d2h:
        lines.append(
            f"| Transferência GPU→CPU (D2H) | {d2h['p50_ms']:.3f} | {d2h['p95_ms']:.3f} | "
            f"{d2h['p99_ms']:.3f} | {d2h['mean_ms']:.3f} | {d2h['fps_from_p50']:.1f} | — |"
        )
    e2e_fp32 = bench.get("end_to_end_preprocess_h2d_gpu_fp32_d2h")
    if e2e_fp32:
        lines.append(
            f"| Ponta-a-ponta isolado (Prep + H2D + GPU FP32 + D2H) | {e2e_fp32['p50_ms']:.3f} | {e2e_fp32['p95_ms']:.3f} | "
            f"{e2e_fp32['p99_ms']:.3f} | {e2e_fp32['mean_ms']:.3f} | {e2e_fp32['fps_from_p50']:.1f} | — |"
        )
    e2e = bench.get("end_to_end_preprocess_h2d_gpu_amp_fp16_d2h")
    if e2e:
        lines.append(
            f"| Ponta-a-ponta isolado (Prep + H2D + GPU AMP FP16 + D2H) | {e2e['p50_ms']:.3f} | {e2e['p95_ms']:.3f} | "
            f"{e2e['p99_ms']:.3f} | {e2e['mean_ms']:.3f} | {e2e['fps_from_p50']:.1f} | — |"
        )
    cf = bench.get("cached_visual_feature_benchmark")
    if cf:
        eq = "OK" if cf["numerical_equivalence_passed"] else "FAIL"
        lines.append(
            f"| Opcional: Cache de features visuais (GPU AMP FP16, equiv FP32={eq}, max_diff={cf['numerical_equivalence_fp32_max_abs_diff']:.2e}) "
            f"| {cf['p50_ms']:.3f} | {cf['p95_ms']:.3f} | {cf['p99_ms']:.3f} | {cf['mean_ms']:.3f} | {cf['fps_from_p50']:.1f} | — |"
        )
    lines.extend([
        "",
        f"> **Ressalva metodológica:** {bench['caveat']}",
    ])
    return "\n".join(lines) + "\n"


def save_benchmark_outputs(bench: dict[str, Any], out_json: Path, out_md: Path) -> None:
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_md.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(bench, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    out_md.write_text(format_benchmark_md(bench), encoding="utf-8")


__all__ = [
    "CONTROL_FREQ_HZ",
    "DECISION_BUDGET_MS",
    "format_benchmark_md",
    "run_inference_benchmark",
    "save_benchmark_outputs",
]
