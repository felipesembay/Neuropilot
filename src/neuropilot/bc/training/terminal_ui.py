"""Zero-dependency ANSI terminal dashboard and plain-text logger for BC training.

Visual layout modeled after the NeuroPilot Training terminal mockup:
- Static header with experiment, run_id, architecture, params, device, seed, batch, AMP, dataset sizes.
- Permanent per-epoch summary lines scrolling above the live block.
- Single in-place updating footer block per batch (green progress bar, 2-column metrics grid,
  VRAM, throughput, ETA/elapsed, per-axis loss, early stopping counter, checkpoint status).
- Automatic plain-text fallback when stdout is not a TTY or `--no-ansi` is requested.
- Persistent plain-text log file (`train.log`) written simultaneously for `tail -f`.
"""

from __future__ import annotations

from pathlib import Path
import shutil
import sys
import time
from typing import Any, Mapping, TextIO

from neuropilot.bc.config import TARGET_ORDER

# ANSI escape codes (standard VT100 / xterm-256color, zero external libraries)
_RESET = "\x1b[0m"
_BOLD = "\x1b[1m"
_DIM = "\x1b[2m"
_BLUE = "\x1b[38;5;75m"
_GREEN = "\x1b[38;5;77m"
_BAR_GREEN = "\x1b[38;5;40m"
_BAR_BG = "\x1b[38;5;238m"
_GRAY = "\x1b[38;5;245m"
_WHITE = "\x1b[97m"
_YELLOW = "\x1b[38;5;221m"
_RED = "\x1b[38;5;203m"
_HIDE_CURSOR = "\x1b[?25l"
_SHOW_CURSOR = "\x1b[?25h"


def format_duration(seconds: float | None) -> str:
    if seconds is None or seconds < 0:
        return "--:--"
    total = int(round(seconds))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    if h > 0:
        return f"{h:02d}h {m:02d}m {s:02d}s"
    return f"{m:02d}m {s:02d}s"


def _fmt_float(val: float | None, digits: int = 4) -> str:
    if val is None:
        return "—"
    return f"{val:.{digits}f}"


class TrainingTerminalUI:
    """Clean, flicker-free terminal progress display + persistent plain-text log writer."""

    def __init__(
        self,
        *,
        log_path: Path | None = None,
        enable_ansi: bool = True,
        min_refresh_s: float = 0.08,
        stream: TextIO | None = None,
    ) -> None:
        self._stream = stream or sys.stdout
        self._is_tty = bool(enable_ansi and hasattr(self._stream, "isatty") and self._stream.isatty())
        self._min_refresh_s = float(min_refresh_s)
        self._last_draw_t = 0.0
        self._live_lines = 0
        self._status_line = "Initializing training..."
        self._status_level = "info"
        self._log_file: TextIO | None = None
        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            self._log_file = log_path.open("a", encoding="utf-8")

    def _width(self) -> int:
        cols = shutil.get_terminal_size(fallback=(88, 28)).columns
        return max(68, min(cols, 112))

    def _c(self, text: str, code: str) -> str:
        return f"{code}{text}{_RESET}" if self._is_tty else text

    def _log_plain(self, line: str) -> None:
        if self._log_file is not None:
            ts = time.strftime("%Y-%m-%d %H:%M:%S")
            self._log_file.write(f"[{ts}] {line}\n")
            self._log_file.flush()

    def _clear_live_block(self) -> None:
        if not self._is_tty or self._live_lines <= 0:
            return
        self._stream.write(f"\x1b[{self._live_lines}F\x1b[J")
        self._stream.flush()
        self._live_lines = 0

    def start(self, header: Mapping[str, Any]) -> None:
        """Render the top static experiment header once."""
        w = self._width()
        rule = "─" * w
        title = f"NEUROPILOT | {header['experiment_id']} {header['architecture']}"
        seq_len = int(header.get("sequence_length", 1))
        grad_accum = int(header.get("grad_accum_steps", 1))
        eff_bs = int(header["batch_size"]) * grad_accum
        batch_str = (
            f"{header['batch_size']} (accum={grad_accum}, eff={eff_bs})"
            if grad_accum > 1
            else str(header["batch_size"])
        )
        trainable = header.get("trainable_params")
        params_str = (
            f"{header['params']:,} (trainable: {trainable:,})"
            if trainable is not None and trainable != header["params"]
            else f"{header['params']:,}"
        )
        meta_lines = [
            f"Run ID: {header['run_id']} | Regime: {header['regime']} | Params: {params_str}",
            f"Device: {header['device_name']}",
            f"Seed: {header['seed']} | Batch: {batch_str} | AMP: {'FP16' if header['amp'] else 'FP32'}",
            f"Train: {header['train_samples']} | Validation: {header['val_samples']}",
            f"Input: RGB {header['width']}x{header['height']} | T={seq_len} | {header['target_hz']} Hz",
        ]
        if header.get("overfit_subset_size"):
            meta_lines.append(
                f"Mode: OVERFIT SANITY TEST (subset={header['overfit_subset_size']} train samples only)"
            )

        if self._is_tty:
            self._stream.write(_HIDE_CURSOR)
            self._stream.write(f"\n{self._c(title, _BOLD + _BLUE)}\n\n")
            for ln in meta_lines:
                self._stream.write(f"{self._c(ln, _GRAY)}\n")
            self._stream.write(f"\n{self._c(rule, _BAR_BG)}\n\n")
        else:
            self._stream.write(f"\n{title}\n")
            for ln in meta_lines:
                self._stream.write(f"{ln}\n")
            self._stream.write(f"{rule}\n")
        self._stream.flush()

        self._log_plain(title)
        for ln in meta_lines:
            self._log_plain(ln)

    def update_batch(
        self,
        *,
        epoch: int,
        total_epochs: int,
        batch_idx: int,
        total_batches: int,
        train_loss: float,
        best_val_loss: float | None,
        lr: float,
        vram_used_gb: float | None,
        vram_total_gb: float | None,
        throughput: float,
        elapsed_s: float,
        eta_s: float | None,
        early_stop_count: int,
        early_stop_patience: int,
        train_axis_losses: Mapping[str, float] | None = None,
        force: bool = False,
    ) -> None:
        """Update the in-place live progress block (TTY only; non-TTY avoids per-batch spam)."""
        if not self._is_tty:
            return
        now = time.monotonic()
        if not force and batch_idx < total_batches and (now - self._last_draw_t) < self._min_refresh_s:
            return
        self._last_draw_t = now

        w = self._width()
        col_w = w // 2
        left_ep = f"Epoch {epoch:03d}/{total_epochs:03d}"
        right_bt = f"{batch_idx}/{total_batches} batches"
        gap_top = max(1, w - len(left_ep) - len(right_bt))
        line_ep = f"{self._c(left_ep, _BOLD + _GREEN)}{' ' * gap_top}{self._c(right_bt, _WHITE)}"

        frac = min(1.0, max(0.0, batch_idx / max(total_batches, 1)))
        filled = int(round(frac * w))
        bar = (
            self._c("━" * filled, _BAR_GREEN)
            + self._c("━" * (w - filled), _BAR_BG)
        )

        def _row(l_label: str, r_label: str, l_val: str, r_val: str) -> list[str]:
            lbl = (
                f"{self._c(l_label.ljust(col_w), _GRAY)}"
                f"{self._c(r_label, _GRAY)}"
            )
            val = (
                f"{self._c(l_val.ljust(col_w), _BOLD + _WHITE)}"
                f"{self._c(r_val, _BOLD + _WHITE)}"
            )
            return [lbl, val]

        vram_str = (
            f"{vram_used_gb:.2f} / {vram_total_gb:.2f} GB"
            if vram_used_gb is not None and vram_total_gb is not None
            else "CPU mode"
        )
        thr_str = f"{throughput:,.1f} samples/s"
        eta_str = f"{format_duration(eta_s)}  (elapsed {format_duration(elapsed_s)})"
        es_str = f"{early_stop_count} / {early_stop_patience}" if early_stop_patience > 0 else "disabled"

        if train_axis_losses:
            ax_str = " / ".join(f"{train_axis_losses[a]:.4f}" for a in TARGET_ORDER)
        else:
            ax_str = "—"

        status_color = {
            "ok": _GREEN,
            "warn": _YELLOW,
            "error": _RED,
        }.get(self._status_level, _GRAY)

        lines = [
            line_ep,
            bar,
            *_row("Train Loss", "Best Val Loss", f"{train_loss:.4f}", _fmt_float(best_val_loss)),
            "",
            *_row("Learning Rate", "VRAM", f"{lr:.6g}", vram_str),
            "",
            *_row("Throughput", "ETA", thr_str, eta_str),
            "",
            *_row("Train Axes (T / Y / P / R)", "Early Stopping", ax_str, es_str),
            self._c("─" * w, _BAR_BG),
            self._c(self._status_line, status_color),
        ]

        self._clear_live_block()
        self._stream.write("\n".join(lines) + "\n")
        self._stream.flush()
        self._live_lines = len(lines)

    def log_epoch(
        self,
        *,
        epoch: int,
        total_epochs: int,
        train_loss: float,
        val_loss: float | None,
        val_axis_losses: Mapping[str, float] | None,
        train_axis_losses: Mapping[str, float],
        lr: float,
        best_val_loss: float | None,
        is_best: bool,
        early_stop_count: int,
        early_stop_patience: int,
        epoch_time_s: float,
        samples_per_s: float,
        vram_used_gb: float | None,
    ) -> None:
        """Emit one permanent summary line for a completed epoch above the live panel."""
        self._clear_live_block()

        axes_src = val_axis_losses if val_axis_losses is not None else train_axis_losses
        axes_tag = "ValAxes" if val_axis_losses is not None else "TrAxes"
        axes_str = "/".join(f"{axes_src[a]:.4f}" for a in TARGET_ORDER)
        val_str = f"{val_loss:.4f}" if val_loss is not None else "N/A"
        best_tag = " [BEST]" if is_best else ""
        es_str = f"{early_stop_count}/{early_stop_patience}" if early_stop_patience > 0 else "off"
        vram_part = f" | VRAM: {vram_used_gb:.2f}GB" if vram_used_gb is not None else ""

        plain_line = (
            f"Epoch {epoch:03d}/{total_epochs:03d} | "
            f"Train: {train_loss:.4f} | Val: {val_str} | "
            f"{axes_tag}(T/Y/P/R): {axes_str} | "
            f"LR: {lr:.2e} | ES: {es_str} | "
            f"{samples_per_s:,.0f} samp/s | {epoch_time_s:.1f}s{vram_part}{best_tag}"
        )

        if self._is_tty:
            badge = self._c(" [BEST]", _BOLD + _GREEN) if is_best else ""
            display_line = (
                f"Epoch {epoch:03d}/{total_epochs:03d} | "
                f"Train: {train_loss:.4f} | Val: {val_str} | "
                f"{axes_tag}: {axes_str} | LR: {lr:.2e} | ES: {es_str} | {epoch_time_s:.1f}s{badge}"
            )
            self._stream.write(display_line + "\n")
        else:
            self._stream.write(plain_line + "\n")
        self._stream.flush()
        self._log_plain(plain_line)

        if is_best:
            self._status_line = f"[OK] Best checkpoint saved (epoch {epoch:03d}, val_loss={val_str})."
            self._status_level = "ok"
        else:
            self._status_line = f"[INFO] Last checkpoint updated (epoch {epoch:03d})."
            self._status_level = "info"

    def set_status(self, message: str, *, level: str = "info", persist_line: bool = False) -> None:
        self._status_line = message
        self._status_level = level
        self._log_plain(message)
        if persist_line:
            self._clear_live_block()
            color = {"ok": _GREEN, "warn": _YELLOW, "error": _RED}.get(level, _GRAY)
            self._stream.write(self._c(message, color) + "\n")
            self._stream.flush()

    def close(self) -> None:
        if self._is_tty:
            self._stream.write(_SHOW_CURSOR)
            self._stream.flush()
        if self._log_file is not None:
            try:
                self._log_file.flush()
                self._log_file.close()
            finally:
                self._log_file = None


__all__ = ["TrainingTerminalUI", "format_duration"]
