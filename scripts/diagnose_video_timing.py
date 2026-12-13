"""Diagnóstico temporal controlado da captura de vídeo (Etapa 03 — I1).

Executa experimentos curtos, não interativos e controlados com FFmpeg/X11/NVENC,
sem alterar o simulador FPV nem instalar dependências adicionais.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, asdict
import json
import math
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess
import sys
import threading
import time
import tkinter as tk


SHOWINFO_RE = re.compile(
    r"\[Parsed_showinfo_\d+[^\]]*\]\s+n:\s*(\d+)\s+pts:\s*(-?\d+)\s+pts_time:\s*([-\d.]+).*?checksum:([0-9A-Fa-f]+)"
)
SHOWINFO_TB_RE = re.compile(r"\[Parsed_showinfo_\d+[^\]]*\]\s+config in time_base:\s*(\d+)/(\d+)")
DTS_WARN_RE = re.compile(r"(Invalid DTS|Non-monotonic DTS)", re.IGNORECASE)
INPUT_START_RE = re.compile(r"Input #0, x11grab.*?\n\s+Duration: N/A, start:\s*([\d.]+)", re.DOTALL)


def crc8(val40: int) -> int:
    crc = 0x5A
    for shift in range(32, -1, -8):
        crc ^= (val40 >> shift) & 0xFF
        for _ in range(8):
            crc = ((crc << 1) ^ 0x07) & 0xFF if (crc & 0x80) else (crc << 1) & 0xFF
    return crc


def sample_clock_pair() -> dict:
    """Amostra CLOCK_REALTIME entre duas leituras de CLOCK_MONOTONIC."""
    mono_before = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
    real_ns = time.clock_gettime_ns(time.CLOCK_REALTIME)
    mono_after = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
    mono_mid = (mono_before + mono_after) // 2
    uncertainty_ns = (mono_after - mono_before) // 2
    offset_ns = real_ns - mono_mid  # real_ns ~= mono_ns + offset_ns
    return {
        "mono_mid_ns": mono_mid,
        "real_ns": real_ns,
        "offset_ns": offset_ns,
        "uncertainty_ns": uncertainty_ns,
    }


def quantile(sorted_vals: list[float], q: float) -> float | None:
    if not sorted_vals:
        return None
    idx = (len(sorted_vals) - 1) * q
    lo = math.floor(idx)
    hi = math.ceil(idx)
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (idx - lo)


def summarize_ms(values: list[float]) -> dict:
    if not values:
        return {"count": 0}
    s = sorted(values)
    return {
        "count": len(s),
        "min_ms": round(s[0], 3),
        "p50_ms": round(quantile(s, 0.50), 3),
        "mean_ms": round(statistics.fmean(s), 3),
        "p95_ms": round(quantile(s, 0.95), 3),
        "p99_ms": round(quantile(s, 0.99), 3),
        "max_ms": round(s[-1], 3),
    }


class ResourceMonitor:
    """Coleta CPU do processo FFmpeg, RAM do sistema e GPU/NVENC via nvidia-smi."""

    def __init__(self, pid_fn, interval_s: float = 0.5):
        self._pid_fn = pid_fn
        self._interval_s = interval_s
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self.samples: list[dict] = []
        self._clk_tck = os.sysconf(os.sysconf_names["SC_CLK_TCK"])

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=3.0)

    def _read_proc_cpu_ticks(self, pid: int) -> int | None:
        try:
            stat = Path(f"/proc/{pid}/stat").read_text()
            rparen = stat.rfind(")")
            fields = stat[rparen + 2 :].split()
            return int(fields[11]) + int(fields[12])  # utime + stime
        except (OSError, ValueError, IndexError):
            return None

    def _read_proc_rss_mb(self, pid: int) -> float | None:
        try:
            for line in Path(f"/proc/{pid}/status").read_text().splitlines():
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
        except (OSError, ValueError, IndexError):
            return None
        return None

    def _read_gpu(self) -> dict:
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,utilization.encoder,memory.used",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=1.0,
            ).strip()
            parts = [float(p.strip()) for p in out.splitlines()[0].split(",")]
            return {
                "gpu_util_pct": parts[0],
                "nvenc_util_pct": parts[1],
                "vram_used_mib": parts[2],
            }
        except Exception:
            return {}

    def _run(self) -> None:
        prev_ticks = None
        prev_mono = None
        while not self._stop.is_set():
            now = time.monotonic()
            pid = self._pid_fn()
            sample = {"t_mono": now}
            if pid is not None:
                ticks = self._read_proc_cpu_ticks(pid)
                if ticks is not None and prev_ticks is not None and prev_mono is not None:
                    dt = now - prev_mono
                    if dt > 0:
                        sample["ffmpeg_cpu_pct"] = round(
                            ((ticks - prev_ticks) / self._clk_tck) / dt * 100.0, 2
                        )
                prev_ticks = ticks
                prev_mono = now
                rss = self._read_proc_rss_mb(pid)
                if rss is not None:
                    sample["ffmpeg_rss_mb"] = round(rss, 2)
            sample.update(self._read_gpu())
            self.samples.append(sample)
            self._stop.wait(self._interval_s)

    def summary(self) -> dict:
        def avg_max(key: str) -> dict | None:
            vals = [s[key] for s in self.samples if key in s]
            if not vals:
                return None
            return {"mean": round(statistics.fmean(vals), 2), "max": round(max(vals), 2)}

        return {
            "sample_count": len(self.samples),
            "ffmpeg_cpu_pct": avg_max("ffmpeg_cpu_pct"),
            "ffmpeg_rss_mb": avg_max("ffmpeg_rss_mb"),
            "gpu_util_pct": avg_max("gpu_util_pct"),
            "nvenc_util_pct": avg_max("nvenc_util_pct"),
            "vram_used_mib": avg_max("vram_used_mib"),
        }


class VisualSceneProcess:
    """Janela Tkinter controlada (estática ou dinâmica com código visual temporal)."""

    def __init__(self, mode: str, x: int, y: int, width: int, height: int, log_path: Path):
        self.mode = mode
        self.x = x
        self.y = y
        self.width = width
        self.height = height
        self.log_path = log_path
        self.proc: subprocess.Popen | None = None
        self.window_id: int | None = None
        self.base_mono_ns: int | None = None

    def start(self) -> tuple[int, int]:
        cmd = [
            sys.executable,
            __file__,
            "--scene-worker",
            "--mode",
            self.mode,
            "--x",
            str(self.x),
            "--y",
            str(self.y),
            "--width",
            str(self.width),
            "--height",
            str(self.height),
            "--render-log",
            str(self.log_path),
        ]
        self.proc = subprocess.Popen(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True
        )
        assert self.proc.stdout is not None
        ready_line = self.proc.stdout.readline().strip()
        if not ready_line:
            err = self.proc.stderr.read() if self.proc.stderr else ""
            raise RuntimeError(f"Scene worker failed to start: {err}")
        info = json.loads(ready_line)
        self.window_id = int(info["window_id"])
        self.base_mono_ns = int(info["base_mono_ns"])
        return self.window_id, self.base_mono_ns

    def stop(self) -> None:
        if self.proc is None:
            return
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=2.0)


def run_scene_worker(mode: str, x: int, y: int, width: int, height: int, render_log: Path) -> None:
    """Renderiza cena 1920x1080 controlada com barcode binário de 48 bits."""
    root = tk.Tk()
    root.title(f"NeuroPilot I1 Scene ({mode})")
    root.overrideredirect(True)
    root.geometry(f"{width}x{height}+{x}+{y}")
    root.configure(bg="#101820")

    canvas = tk.Canvas(root, width=width, height=height, bg="#101820", highlightthickness=0)
    canvas.pack(fill=tk.BOTH, expand=True)

    # Barcode de 48 bits em (40, 40), cada bit = 24x48 px (total 1152x48 px)
    bit_rects = []
    for i in range(48):
        bx0 = 40 + i * 24
        rect = canvas.create_rectangle(bx0, 40, bx0 + 24, 88, fill="#000000", outline="")
        bit_rects.append(rect)

    # Elementos geométricos em movimento (simulando portões/obstáculos para o encoder)
    gates = []
    if mode in ("dynamic", "dynamic_complex", "dynamic_irregular"):
        colors = ["#e63946", "#f4a261", "#2a9d8f", "#e9c46a", "#457b9d", "#a8dadc"]
        num_gates = 18 if mode == "dynamic_complex" else 6
        for idx in range(num_gates):
            gx = 100 + idx * 90
            gy = 220 + (idx % 4) * 180
            rect = canvas.create_rectangle(
                gx, gy, gx + 140, gy + 120, outline=colors[idx % len(colors)], width=6
            )
            gates.append((rect, gx, gy, 140, 120))
        if mode == "dynamic_complex":
            # Grade fina para aumentar entropia espacial sob movimento
            for gx in range(0, width, 64):
                canvas.create_line(gx, 120, gx, height, fill="#22303c", width=1)
            for gy in range(120, height, 64):
                canvas.create_line(0, gy, width, gy, fill="#22303c", width=1)

    label_id = canvas.create_text(
        40,
        115,
        anchor="nw",
        text=f"NeuroPilot I1 | mode={mode}",
        fill="#f1faee",
        font=("TkFixedFont", 20, "bold"),
    )

    root.update_idletasks()
    root.update()
    win_id = root.winfo_id()
    base_mono_ns = time.clock_gettime_ns(time.CLOCK_MONOTONIC)

    running = True

    def handle_term(_signum, _frame):
        nonlocal running
        running = False

    signal.signal(signal.SIGTERM, handle_term)
    signal.signal(signal.SIGINT, handle_term)

    print(json.dumps({"window_id": win_id, "base_mono_ns": base_mono_ns}), flush=True)

    seq = 0
    with render_log.open("w", encoding="utf-8") as logf:
        if mode == "static":
            # Desenha 1 único frame fixo com seq=1
            seq = 1
            now_ns = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
            t_100us = ((now_ns - base_mono_ns) // 100_000) & 0xFFFFFF
            val40 = ((seq & 0xFFFF) << 24) | t_100us
            bits48 = (val40 << 8) | crc8(val40)
            for i in range(48):
                bit = (bits48 >> (47 - i)) & 1
                canvas.itemconfig(bit_rects[i], fill="#ffffff" if bit else "#000000")
            root.update()
            after_ns = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
            logf.write(
                json.dumps(
                    {
                        "seq": seq,
                        "t_100us": t_100us,
                        "mono_before_ns": now_ns,
                        "mono_after_ns": after_ns,
                    }
                )
                + "\n"
            )
            logf.flush()
            while running:
                root.update()
                time.sleep(0.05)
        else:
            # Loop alvo ~60 Hz (ou padrão irregular controlado em dynamic_irregular)
            period_ns = 1_000_000_000 // 60
            irregular_pattern = [1, 1, 3, 1, 2, 1, 4, 2]
            step_idx = 0
            next_tick = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
            while running:
                now_ns = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
                if now_ns < next_tick:
                    sleep_s = (next_tick - now_ns) / 1e9
                    if sleep_s > 0.0015:
                        time.sleep(sleep_s - 0.001)
                    continue
                mult = irregular_pattern[step_idx % len(irregular_pattern)] if mode == "dynamic_irregular" else 1
                step_idx += 1
                step_ns = period_ns * mult
                next_tick += step_ns
                if now_ns - next_tick > step_ns * 2:
                    next_tick = now_ns + step_ns

                seq = (seq % 65535) + 1
                mono_before = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
                t_100us = ((mono_before - base_mono_ns) // 100_000) & 0xFFFFFF
                val40 = ((seq & 0xFFFF) << 24) | t_100us
                bits48 = (val40 << 8) | crc8(val40)
                for i in range(48):
                    bit = (bits48 >> (47 - i)) & 1
                    canvas.itemconfig(bit_rects[i], fill="#ffffff" if bit else "#000000")

                # Move elementos proporcionalmente ao seq
                phase = seq * 0.12
                for idx, (rect, bx, by, bw, bh) in enumerate(gates):
                    dx = int(260 * math.sin(phase + idx * 0.7))
                    dy = int(120 * math.cos(phase * 1.3 + idx * 0.5))
                    x0 = max(20, min(width - bw - 20, bx + dx))
                    y0 = max(160, min(height - bh - 20, by + dy))
                    canvas.coords(rect, x0, y0, x0 + bw, y0 + bh)

                canvas.itemconfig(
                    label_id,
                    text=f"NeuroPilot I1 | mode={mode} | seq={seq:05d} | t_ms={t_100us / 10.0:8.1f}",
                )
                root.update()
                mono_after = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
                logf.write(
                    json.dumps(
                        {
                            "seq": seq,
                            "t_100us": t_100us,
                            "mono_before_ns": mono_before,
                            "mono_after_ns": mono_after,
                        }
                    )
                    + "\n"
                )
            logf.flush()

    try:
        root.destroy()
    except tk.TclError:
        pass


def analyze_video_ffprobe(video_path: Path) -> dict:
    """Extrai metadados do stream, pacotes e frames via ffprobe."""
    stream_cmd = [
        "ffprobe",
        "-hide_banner",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-count_frames",
        "-show_entries",
        "stream=codec_name,profile,width,height,has_b_frames,r_frame_rate,avg_frame_rate,time_base,nb_frames,nb_read_frames,bit_rate,duration",
        "-of",
        "json",
        str(video_path),
    ]
    stream_out = json.loads(subprocess.check_output(stream_cmd, text=True))
    stream = stream_out["streams"][0]

    frames_cmd = [
        "ffprobe",
        "-hide_banner",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "frame=pts,pts_time,pkt_dts,pkt_dts_time,pict_type",
        "-of",
        "json",
        str(video_path),
    ]
    frames_out = json.loads(subprocess.check_output(frames_cmd, text=True))
    frames = frames_out.get("frames", [])

    tb_num, tb_den = [int(x) for x in stream["time_base"].split("/")]
    pts_ns_list: list[int] = []
    pict_counts: dict[str, int] = {}
    for f in frames:
        pt = f.get("pict_type", "?")
        pict_counts[pt] = pict_counts.get(pt, 0) + 1
        if "pts" in f:
            pts_ns = round(int(f["pts"]) * 1_000_000_000 * tb_num / tb_den)
            pts_ns_list.append(pts_ns)

    deltas_ms = []
    zero_intervals = 0
    regressions = 0
    for a, b in zip(pts_ns_list, pts_ns_list[1:]):
        d = (b - a) / 1e6
        deltas_ms.append(d)
        if b == a:
            zero_intervals += 1
        elif b < a:
            regressions += 1

    # Checa frames decodificados consecutivamente idênticos via framemd5
    md5_cmd = [
        "ffmpeg",
        "-hide_banner",
        "-v",
        "error",
        "-i",
        str(video_path),
        "-fps_mode",
        "passthrough",
        "-f",
        "framemd5",
        "-",
    ]
    md5_out = subprocess.check_output(md5_cmd, text=True)
    hashes = []
    for line in md5_out.splitlines():
        if line and not line.startswith("#"):
            hashes.append(line.split(",")[-1].strip())
    identical_pairs = sum(1 for a, b in zip(hashes, hashes[1:]) if a == b)

    duration_s = float(stream["duration"]) if stream.get("duration") else (
        (pts_ns_list[-1] - pts_ns_list[0]) / 1e9 if len(pts_ns_list) >= 2 else 0.0
    )
    nb_read = int(stream.get("nb_read_frames") or len(frames))
    effective_fps = (nb_read - 1) / ((pts_ns_list[-1] - pts_ns_list[0]) / 1e9) if (
        len(pts_ns_list) >= 2 and pts_ns_list[-1] > pts_ns_list[0]
    ) else 0.0

    size_bytes = video_path.stat().st_size
    bitrate_mbps = (size_bytes * 8 / duration_s / 1e6) if duration_s > 0 else 0.0

    return {
        "codec": stream.get("codec_name"),
        "profile": stream.get("profile"),
        "resolution": f"{stream.get('width')}x{stream.get('height')}",
        "has_b_frames": stream.get("has_b_frames"),
        "pict_types": pict_counts,
        "time_base": stream.get("time_base"),
        "nb_read_frames": nb_read,
        "duration_s": round(duration_s, 4),
        "effective_fps": round(effective_fps, 3),
        "size_mb": round(size_bytes / (1024 * 1024), 3),
        "mb_per_min": round((size_bytes / (1024 * 1024)) / duration_s * 60.0, 2) if duration_s > 0 else 0.0,
        "bitrate_mbps": round(bitrate_mbps, 2),
        "pts_deltas_ms": summarize_ms(deltas_ms),
        "zero_pts_intervals": zero_intervals,
        "pts_regressions": regressions,
        "identical_decoded_pairs": identical_pairs,
        "identical_decoded_pct": round(identical_pairs / max(1, len(hashes) - 1) * 100.0, 2),
        "pts_ns_list": pts_ns_list,
    }


def decode_visual_barcodes(video_path: Path) -> list[dict]:
    """Decodifica o barcode visual de 48 bits (40,40, 1152x48) de cada frame do vídeo."""
    w, h = 1152, 48
    frame_size = w * h
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-v",
        "error",
        "-i",
        str(video_path),
        "-fps_mode",
        "passthrough",
        "-vf",
        f"crop={w}:{h}:40:40,format=gray",
        "-f",
        "rawvideo",
        "-",
    ]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None
    results = []
    frame_idx = 0
    while True:
        buf = proc.stdout.read(frame_size)
        if not buf or len(buf) < frame_size:
            break
        bits = 0
        ambiguous = 0
        for bit_i in range(48):
            cx = bit_i * 24 + 12
            # Média de um bloco 8x8 no centro do retângulo 24x48
            total = 0
            for yy in range(20, 28):
                row_off = yy * w + (cx - 4)
                total += sum(buf[row_off : row_off + 8])
            mean_val = total / 64.0
            if mean_val > 190:
                bit = 1
            elif mean_val < 65:
                bit = 0
            else:
                ambiguous += 1
                bit = 1 if mean_val >= 128 else 0
            bits = (bits << 1) | bit

        val40 = bits >> 8
        rx_crc = bits & 0xFF
        ok_crc = (rx_crc == crc8(val40)) and (ambiguous == 0)
        seq = (val40 >> 24) & 0xFFFF
        t_100us = val40 & 0xFFFFFF
        results.append(
            {
                "frame_id": frame_idx,
                "seq": seq,
                "t_100us": t_100us,
                "crc_ok": ok_crc,
                "ambiguous_bits": ambiguous,
            }
        )
        frame_idx += 1

    proc.wait()
    return results


def parse_showinfo_log(log_path: Path, arrival_times: list[tuple[int, int]] | None = None) -> dict:
    text = log_path.read_text(encoding="utf-8", errors="replace")
    dts_warnings = len(DTS_WARN_RE.findall(text))
    start_m = INPUT_START_RE.search(text)
    input_start_s = float(start_m.group(1)) if start_m else None
    tb_m = SHOWINFO_TB_RE.search(text)
    showinfo_time_base = f"{tb_m.group(1)}/{tb_m.group(2)}" if tb_m else None
    tb_num = int(tb_m.group(1)) if tb_m else 1
    tb_den = int(tb_m.group(2)) if tb_m else 1_000_000

    entries = []
    for m in SHOWINFO_RE.finditer(text):
        entries.append(
            {
                "n": int(m.group(1)),
                "pts": int(m.group(2)),
                "pts_time_s": float(m.group(3)),
                "checksum": m.group(4),
            }
        )

    identical_raw_pairs = sum(
        1 for a, b in zip(entries, entries[1:]) if a["checksum"] == b["checksum"]
    )
    return {
        "dts_warnings": dts_warnings,
        "input_start_s": input_start_s,
        "showinfo_time_base": showinfo_time_base,
        "tb_num": tb_num,
        "tb_den": tb_den,
        "showinfo_count": len(entries),
        "identical_raw_pairs": identical_raw_pairs,
        "identical_raw_pct": round(
            identical_raw_pairs / max(1, len(entries) - 1) * 100.0, 2
        ) if len(entries) > 1 else None,
        "entries": entries,
    }


def run_capture_experiment(
    name: str,
    out_dir: Path,
    scene_mode: str,
    ffmpeg_builder,
    duration_s: float = 10.0,
    x: int = 0,
    y: int = 0,
    width: int = 1920,
    height: int = 1080,
    interrupt_mode: str = "duration",
    remux_to_mp4: bool = False,
) -> dict:
    exp_dir = out_dir / name
    exp_dir.mkdir(parents=True, exist_ok=True)
    render_log = exp_dir / "render_log.jsonl"
    ffmpeg_log = exp_dir / "ffmpeg.log"

    scene = VisualSceneProcess(scene_mode, x, y, width, height, render_log)
    win_id, base_mono_ns = scene.start()
    time.sleep(0.4)  # estabiliza janela X11

    raw_ext = "mkv" if remux_to_mp4 else "mp4"
    raw_video = exp_dir / f"capture.{raw_ext}"
    final_video = exp_dir / "session.mp4"
    if raw_video.exists():
        raw_video.unlink()
    if final_video.exists():
        final_video.unlink()

    cmd = ffmpeg_builder(
        display=os.environ.get("DISPLAY", ":1"),
        win_id=win_id,
        x=x,
        y=y,
        width=width,
        height=height,
        duration_s=duration_s,
        output_path=str(raw_video),
    )

    clock_samples: list[dict] = [sample_clock_pair()]
    showinfo_arrivals: list[tuple[int, int]] = []

    proc_ref: dict[str, subprocess.Popen | None] = {"proc": None}
    monitor = ResourceMonitor(lambda: proc_ref["proc"].pid if proc_ref["proc"] else None, 0.5)

    t_launch_mono = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    proc_ref["proc"] = proc
    monitor.start()

    # Thread para amostrar relógios periodicamente durante a captura
    stop_clock = threading.Event()

    def clock_sampler():
        while not stop_clock.wait(1.0):
            clock_samples.append(sample_clock_pair())

    clk_thread = threading.Thread(target=clock_sampler, daemon=True)
    clk_thread.start()

    # Lê stderr linha a linha registrando chegada do showinfo (para medir latência de stderr, NÃO aquisição)
    def stderr_reader():
        assert proc.stderr is not None
        with ffmpeg_log.open("w", encoding="utf-8") as lf:
            for line in proc.stderr:
                arrival_ns = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
                lf.write(line)
                m = SHOWINFO_RE.search(line)
                if m:
                    showinfo_arrivals.append((int(m.group(1)), arrival_ns))

    err_thread = threading.Thread(target=stderr_reader, daemon=True)
    err_thread.start()

    if interrupt_mode == "graceful_q":
        time.sleep(duration_s)
        if proc.poll() is None and proc.stdin is not None:
            try:
                proc.stdin.write("q\n")
                proc.stdin.flush()
            except OSError:
                pass
        proc.wait(timeout=10.0)
    elif interrupt_mode == "sigint":
        time.sleep(duration_s)
        if proc.poll() is None:
            proc.send_signal(signal.SIGINT)
        proc.wait(timeout=10.0)
    elif interrupt_mode == "sigkill":
        time.sleep(duration_s)
        if proc.poll() is None:
            proc.kill()
        proc.wait(timeout=5.0)
    else:
        proc.wait(timeout=duration_s + 15.0)

    stop_clock.set()
    clk_thread.join(timeout=2.0)
    err_thread.join(timeout=5.0)
    monitor.stop()
    clock_samples.append(sample_clock_pair())
    t_end_mono = time.clock_gettime_ns(time.CLOCK_MONOTONIC)
    scene.stop()

    remux_time_ms = None
    if remux_to_mp4:
        t0 = time.monotonic()
        subprocess.check_call(
            [
                "ffmpeg",
                "-hide_banner",
                "-v",
                "error",
                "-y",
                "-i",
                str(raw_video),
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                str(final_video),
            ]
        )
        remux_time_ms = round((time.monotonic() - t0) * 1000.0, 2)
    else:
        raw_video.rename(final_video)

    # Analisa vídeo salvo
    video_info = analyze_video_ffprobe(final_video)
    log_info = parse_showinfo_log(ffmpeg_log, showinfo_arrivals)

    # Analisa conversão de relógio
    offsets = [c["offset_ns"] for c in clock_samples]
    uncertainties = [c["uncertainty_ns"] for c in clock_samples]
    offset_mean_ns = round(statistics.fmean(offsets))
    offset_span_us = round((max(offsets) - min(offsets)) / 1000.0, 3)
    max_bracket_uncertainty_us = round(max(uncertainties) / 1000.0, 3)

    # Validação de timestamps do showinfo vs ffprobe e barcode visual
    sync_analysis: dict = {
        "clock_samples": len(clock_samples),
        "offset_mean_ns": offset_mean_ns,
        "offset_span_us": offset_span_us,
        "max_bracket_uncertainty_us": max_bracket_uncertainty_us,
        "returncode": proc.returncode,
        "wall_elapsed_s": round((t_end_mono - t_launch_mono) / 1e9, 3),
        "remux_time_ms": remux_time_ms,
    }

    entries = log_info["entries"]
    pts_ns_list = video_info.pop("pts_ns_list")

    if entries:
        # Verifica se showinfo pts está em CLOCK_REALTIME (us, ~1.79e15)
        first_pts = entries[0]["pts"]
        is_epoch_us = first_pts > 1_000_000_000_000_000
        sync_analysis["showinfo_pts_is_epoch_us"] = is_epoch_us
        sync_analysis["showinfo_vs_ffprobe_count_match"] = len(entries) == len(pts_ns_list)

        if is_epoch_us:
            tb_num = log_info["tb_num"]
            tb_den = log_info["tb_den"]
            capture_mono_ns_list = [
                round(e["pts"] * 1_000_000_000 * tb_num / tb_den) - offset_mean_ns
                for e in entries
            ]
            # Compara deltas relativos (showinfo vs MP4 PTS)
            if len(capture_mono_ns_list) == len(pts_ns_list) and len(pts_ns_list) >= 2:
                rel_errors_ms = []
                base_cap = capture_mono_ns_list[0]
                base_pts = pts_ns_list[0]
                for cap_ns, pts_ns in zip(capture_mono_ns_list, pts_ns_list):
                    err_ms = ((pts_ns - base_pts) - (cap_ns - base_cap)) / 1e6
                    rel_errors_ms.append(abs(err_ms))
                sync_analysis["showinfo_vs_mp4_pts_abs_err_ms"] = summarize_ms(rel_errors_ms)

            # Latência de chegada no stderr (prova por que stderr != aquisição)
            if len(showinfo_arrivals) == len(capture_mono_ns_list):
                stderr_lags_ms = [
                    (arr_ns - cap_ns) / 1e6
                    for (_, arr_ns), cap_ns in zip(showinfo_arrivals, capture_mono_ns_list)
                ]
                sync_analysis["stderr_arrival_lag_ms"] = summarize_ms(stderr_lags_ms)
        else:
            capture_mono_ns_list = None
    else:
        capture_mono_ns_list = None

    # Decodifica barcode visual e cruza com render_log e capture_mono_ns
    barcodes = decode_visual_barcodes(final_video)
    render_map = {}
    if render_log.exists():
        for line in render_log.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                render_map[rec["seq"]] = rec

    crc_valid = sum(1 for b in barcodes if b["crc_ok"])
    crc_failed = len(barcodes) - crc_valid
    valid_seqs = [b["seq"] for b in barcodes if b["crc_ok"]]
    seq_regressions = sum(1 for a, b in zip(valid_seqs, valid_seqs[1:]) if b < a)
    seq_repeats = sum(1 for a, b in zip(valid_seqs, valid_seqs[1:]) if b == a)
    seq_skips = sum(max(0, b - a - 1) for a, b in zip(valid_seqs, valid_seqs[1:]) if b > a)

    barcode_summary: dict = {
        "decoded_frames": len(barcodes),
        "crc_valid": crc_valid,
        "crc_failed": crc_failed,
        "unique_render_seqs": len(set(valid_seqs)),
        "seq_regressions": seq_regressions,
        "seq_repeats": seq_repeats,
        "seq_skips_total": seq_skips,
    }

    if capture_mono_ns_list is not None and len(barcodes) > 0:
        # Alinha sobre o prefixo comum (exato quando showinfo_count == decoded_frames)
        n_common = min(len(capture_mono_ns_list), len(barcodes))
        # Teste de deslocamento (shift = -2..+2) para provar correspondência individual frame-a-frame:
        # Para cada frame i com barcode seq_i, o instante de captura real deve ocorrer após
        # mono_before(seq_i) e antes de mono_after(seq_i + 1) (quando seq_i + 1 existe).
        shift_checks = {}
        for shift in (-2, -1, 0, 1, 2):
            checked = 0
            causal_violations = 0  # capture < mono_before(seq_i)
            stale_violations = 0   # capture > mono_after(seq_i + 1) + 5ms
            first_seen_lags = []
            last_s = None
            for i in range(n_common):
                j = i + shift
                if j < 0 or j >= len(capture_mono_ns_list):
                    continue
                b = barcodes[i]
                if not b["crc_ok"] or b["seq"] not in render_map:
                    continue
                rec = render_map[b["seq"]]
                cap_ns = capture_mono_ns_list[j]
                checked += 1
                if cap_ns < rec["mono_before_ns"]:
                    causal_violations += 1
                next_rec = render_map.get(b["seq"] + 1)
                if next_rec is not None and cap_ns > next_rec["mono_after_ns"] + 5_000_000:
                    stale_violations += 1
                if b["seq"] != last_s:
                    first_seen_lags.append((cap_ns - rec["mono_after_ns"]) / 1e6)
                    last_s = b["seq"]
            shift_checks[str(shift)] = {
                "checked": checked,
                "causal_violations": causal_violations,
                "stale_violations_gt5ms": stale_violations,
                "total_violations": causal_violations + stale_violations,
                "first_seen_lag_ms": summarize_ms(first_seen_lags),
            }
        barcode_summary["shift_correspondence_check"] = shift_checks

        first_seen_lags_ms = []
        all_lags_ms = []
        last_seq = None
        for b, cap_ns in zip(barcodes[:n_common], capture_mono_ns_list[:n_common]):
            if b["crc_ok"] and b["seq"] in render_map:
                rec = render_map[b["seq"]]
                lag_ms = (cap_ns - rec["mono_after_ns"]) / 1e6
                all_lags_ms.append(lag_ms)
                if b["seq"] != last_seq:
                    first_seen_lags_ms.append(lag_ms)
                    last_seq = b["seq"]
        barcode_summary["capture_minus_render_first_seen_ms"] = summarize_ms(first_seen_lags_ms)
        barcode_summary["capture_minus_render_all_ms"] = summarize_ms(all_lags_ms)
        if first_seen_lags_ms:
            barcode_summary["first_seen_lag_span_ms"] = round(
                max(first_seen_lags_ms) - min(first_seen_lags_ms), 3
            )

    result = {
        "name": name,
        "scene_mode": scene_mode,
        "interrupt_mode": interrupt_mode,
        "remux_to_mp4": remux_to_mp4,
        "ffmpeg_cmd": cmd,
        "video": video_info,
        "log": {k: v for k, v in log_info.items() if k != "entries"},
        "sync": sync_analysis,
        "barcode": barcode_summary,
        "resources": monitor.summary(),
    }
    (exp_dir / "result.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


# --- Builders de comandos FFmpeg (alterando uma variável por vez) ---


def cmd_e1_etapa01_baseline(*, display, win_id, duration_s, output_path, **_):
    """Exata configuração da Etapa 01: x11grab window_id + h264_nvenc default + passthrough."""
    return [
        "ffmpeg", "-nostdin", "-y", "-hide_banner",
        "-f", "x11grab", "-draw_mouse", "0", "-framerate", "60",
        "-video_size", "1920x1080", "-window_id", str(win_id), "-i", display,
        "-t", str(duration_s), "-an",
        "-c:v", "h264_nvenc", "-pix_fmt", "yuv420p",
        "-fps_mode", "passthrough",
        output_path,
    ]


def cmd_e2_no_bframes_ll(*, display, win_id, duration_s, output_path, **_):
    """Variável isolada: h264_nvenc sem B-frames (-bf 0 -tune ll -preset p4 -rc vbr -cq 21 -b:v 0)."""
    return [
        "ffmpeg", "-nostdin", "-y", "-hide_banner",
        "-f", "x11grab", "-draw_mouse", "0", "-framerate", "60",
        "-video_size", "1920x1080", "-window_id", str(win_id), "-i", display,
        "-t", str(duration_s), "-an",
        "-c:v", "h264_nvenc", "-preset", "p4", "-tune", "ll", "-bf", "0",
        "-rc", "vbr", "-cq", "21", "-b:v", "0",
        "-pix_fmt", "yuv420p", "-fps_mode", "passthrough",
        output_path,
    ]


def cmd_e3_region_copyts_showinfo(*, display, x, y, width, height, duration_s, output_path, **_):
    """Variável isolada: região +X,Y, thread_queue_size, -copyts + showinfo + setpts + timescale 1M."""
    return [
        "ffmpeg", "-y", "-hide_banner",
        "-thread_queue_size", "64",
        "-f", "x11grab", "-draw_mouse", "0", "-framerate", "60",
        "-video_size", f"{width}x{height}", "-i", f"{display}+{x},{y}",
        "-t", str(duration_s), "-an",
        "-copyts",
        "-vf", "showinfo,setpts=PTS-STARTPTS",
        "-c:v", "h264_nvenc", "-preset", "p4", "-tune", "ll", "-bf", "0",
        "-rc", "vbr", "-cq", "21", "-b:v", "0",
        "-pix_fmt", "yuv420p", "-fps_mode", "passthrough",
        "-video_track_timescale", "1000000",
        output_path,
    ]


def cmd_e2b_bf0_qsize64(*, display, win_id, duration_s, output_path, **_):
    """Variável isolada sobre E2: adiciona apenas -thread_queue_size 64."""
    return [
        "ffmpeg", "-nostdin", "-y", "-hide_banner",
        "-thread_queue_size", "64",
        "-f", "x11grab", "-draw_mouse", "0", "-framerate", "60",
        "-video_size", "1920x1080", "-window_id", str(win_id), "-i", display,
        "-t", str(duration_s), "-an",
        "-c:v", "h264_nvenc", "-preset", "p4", "-tune", "ll", "-bf", "0",
        "-rc", "vbr", "-cq", "21", "-b:v", "0",
        "-pix_fmt", "yuv420p", "-fps_mode", "passthrough",
        output_path,
    ]


def cmd_e2c_bf0_qsize64_etb(*, display, win_id, duration_s, output_path, **_):
    """Variável isolada sobre E2b: adiciona -enc_time_base -1 e -video_track_timescale 1000000."""
    return [
        "ffmpeg", "-nostdin", "-y", "-hide_banner",
        "-thread_queue_size", "64",
        "-f", "x11grab", "-draw_mouse", "0", "-framerate", "60",
        "-video_size", "1920x1080", "-window_id", str(win_id), "-i", display,
        "-t", str(duration_s), "-an",
        "-c:v", "h264_nvenc", "-preset", "p4", "-tune", "ll", "-bf", "0",
        "-rc", "vbr", "-cq", "21", "-b:v", "0",
        "-pix_fmt", "yuv420p", "-fps_mode", "passthrough",
        "-enc_time_base", "-1",
        "-video_track_timescale", "1000000",
        output_path,
    ]


def cmd_e5a_fmp4_graceful(*, display, x, y, width, height, output_path, **_):
    """Configuração candidata: região + qsize64 + copyts/showinfo + enc_time_base -1 + fMP4."""
    return [
        "ffmpeg", "-y", "-hide_banner",
        "-thread_queue_size", "64",
        "-f", "x11grab", "-draw_mouse", "0", "-framerate", "60",
        "-video_size", f"{width}x{height}", "-i", f"{display}+{x},{y}",
        "-an",
        "-copyts",
        "-vf", "showinfo,setpts=PTS-STARTPTS",
        "-c:v", "h264_nvenc", "-preset", "p4", "-tune", "ll", "-bf", "0",
        "-g", "60",
        "-rc", "vbr", "-cq", "21", "-b:v", "0",
        "-pix_fmt", "yuv420p", "-fps_mode", "passthrough",
        "-enc_time_base", "-1",
        "-video_track_timescale", "1000000",
        "-movflags", "+frag_keyframe+empty_moov+default_base_moof",
        output_path,
    ]


def cmd_e5b_mkv_remux(*, display, x, y, width, height, output_path, **_):
    """Alternativa: gravação em MKV + encerramento por SIGINT + remux lossless para MP4."""
    return [
        "ffmpeg", "-y", "-hide_banner",
        "-thread_queue_size", "64",
        "-f", "x11grab", "-draw_mouse", "0", "-framerate", "60",
        "-video_size", f"{width}x{height}", "-i", f"{display}+{x},{y}",
        "-an",
        "-copyts",
        "-vf", "showinfo,setpts=PTS-STARTPTS",
        "-c:v", "h264_nvenc", "-preset", "p4", "-tune", "ll", "-bf", "0",
        "-g", "60",
        "-rc", "vbr", "-cq", "21", "-b:v", "0",
        "-pix_fmt", "yuv420p", "-fps_mode", "passthrough",
        "-enc_time_base", "-1",
        output_path,
    ]


def cmd_e6_preset_p2_complex(*, display, x, y, width, height, output_path, **_):
    """Variável isolada: preset p2 em cena dinâmica complexa com fMP4 e -enc_time_base -1."""
    return [
        "ffmpeg", "-y", "-hide_banner",
        "-thread_queue_size", "64",
        "-f", "x11grab", "-draw_mouse", "0", "-framerate", "60",
        "-video_size", f"{width}x{height}", "-i", f"{display}+{x},{y}",
        "-an",
        "-copyts",
        "-vf", "showinfo,setpts=PTS-STARTPTS",
        "-c:v", "h264_nvenc", "-preset", "p2", "-tune", "ll", "-bf", "0",
        "-g", "60",
        "-rc", "vbr", "-cq", "21", "-b:v", "0",
        "-pix_fmt", "yuv420p", "-fps_mode", "passthrough",
        "-enc_time_base", "-1",
        "-video_track_timescale", "1000000",
        "-movflags", "+frag_keyframe+empty_moov+default_base_moof",
        output_path,
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-worker", action="store_true")
    parser.add_argument("--mode", default="static")
    parser.add_argument("--x", type=int, default=0)
    parser.add_argument("--y", type=int, default=0)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--render-log", type=Path, default=Path("/tmp/render.jsonl"))
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("data/sessions/_diagnostics/i1"),
    )
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--only", nargs="*", help="Executa apenas experimentos selecionados")
    args = parser.parse_args()

    if args.scene_worker:
        run_scene_worker(args.mode, args.x, args.y, args.width, args.height, args.render_log)
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    out_summary = args.out_dir / "summary.json"
    summary = json.loads(out_summary.read_text(encoding="utf-8")) if out_summary.exists() else {}

    # E0: análise do artefato existente da Etapa 01
    e0_video = Path("data/sessions/_diagnostics/voo-20261211-233714.mp4")
    e0_log = Path("data/sessions/_diagnostics/voo-20261211-233714.log")
    if e0_video.exists() and (not args.only or "E0" in args.only):
        v0 = analyze_video_ffprobe(e0_video)
        v0.pop("pts_ns_list", None)
        l0 = parse_showinfo_log(e0_log)
        summary["E0_etapa01_voo"] = {
            "video": v0,
            "log": {k: v for k, v in l0.items() if k != "entries"},
        }

    experiments = [
        ("E1_static_etapa01", "static", cmd_e1_etapa01_baseline, args.duration, "duration", False),
        ("E2_static_bf0_ll", "static", cmd_e2_no_bframes_ll, args.duration, "duration", False),
        ("E2b_static_bf0_qsize64", "static", cmd_e2b_bf0_qsize64, args.duration, "duration", False),
        ("E2c_static_bf0_qsize64_etb", "static", cmd_e2c_bf0_qsize64_etb, args.duration, "duration", False),
        ("E3_static_region_copyts", "static", cmd_e3_region_copyts_showinfo, args.duration, "duration", False),
        ("E4_dynamic_region_copyts", "dynamic", cmd_e3_region_copyts_showinfo, args.duration, "duration", False),
        ("E4b_irregular_fmp4_etb", "dynamic_irregular", cmd_e5a_fmp4_graceful, args.duration, "graceful_q", False),
        ("E5a_dynamic_fmp4_q", "dynamic", cmd_e5a_fmp4_graceful, args.duration, "graceful_q", False),
        ("E5b_dynamic_mkv_sigint", "dynamic", cmd_e5b_mkv_remux, args.duration, "sigint", True),
        ("E5c_dynamic_fmp4_sigkill", "dynamic", cmd_e5a_fmp4_graceful, 5.0, "sigkill", False),
        ("E6_complex_p2_fmp4", "dynamic_complex", cmd_e6_preset_p2_complex, args.duration, "graceful_q", False),
    ]

    for name, mode, builder, dur, intr, remux in experiments:
        if args.only and name not in args.only and name.split("_")[0] not in args.only:
            continue
        print(f"==> Executando {name} (mode={mode}, dur={dur}s, intr={intr})...", flush=True)
        res = run_capture_experiment(
            name=name,
            out_dir=args.out_dir,
            scene_mode=mode,
            ffmpeg_builder=builder,
            duration_s=dur,
            x=args.x,
            y=args.y,
            width=args.width,
            height=args.height,
            interrupt_mode=intr,
            remux_to_mp4=remux,
        )
        summary[name] = res
        v = res["video"]
        b = res["barcode"]
        print(
            f"    frames={v['nb_read_frames']} fps={v['effective_fps']} "
            f"dts_warn={res['log']['dts_warnings']} zero_pts={v['zero_pts_intervals']} "
            f"max_dt={v['pts_deltas_ms'].get('max_ms')}ms "
            f"dup_dec={v['identical_decoded_pct']}% "
            f"crc_ok={b['crc_valid']}/{b['decoded_frames']} "
            f"mb/min={v['mb_per_min']}",
            flush=True,
        )

    out_summary = args.out_dir / "summary.json"
    out_summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nResumo salvo em {out_summary}", flush=True)


if __name__ == "__main__":
    main()
