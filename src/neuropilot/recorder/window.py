"""Descoberta somente leitura da região X11 a capturar (I4-B). Não abre nem altera janelas."""

from __future__ import annotations

import os
import re
import subprocess
from typing import Callable

from neuropilot.recorder.config import WindowRegion

_TREE_RE = re.compile(r'^\s*(0x[0-9a-fA-F]+) "(.*)": \(.*?\)\s+(\d+)x(\d+)[+-]')
_MIN_SIZE = 200  # ignora janelas auxiliares invisíveis de toolkits


class WindowDiscoveryError(RuntimeError):
    """Região inexistente, ambígua ou não capturável."""


Runner = Callable[[list[str]], str]


def _run(command: list[str]) -> str:
    try:
        return subprocess.run(command, check=True, capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        raise WindowDiscoveryError(f"Falha ao consultar o X11: {exc}") from exc


def _field(text: str, label: str) -> int:
    match = re.search(rf"{label}:\s*(-?\d+)", text)
    if not match:
        raise WindowDiscoveryError(f"xwininfo sem o campo {label!r}.")
    return int(match.group(1))


def _check(region: WindowRegion) -> WindowRegion:
    if region.width % 2 or region.height % 2:
        raise WindowDiscoveryError(
            f"Dimensões ímpares não são aceitas por yuv420p: {region.width}x{region.height}"
        )
    return region


def region_from_window_id(
    window_id: int, *, display: str, runner: Runner = _run, name: str | None = None
) -> WindowRegion:
    text = runner(["xwininfo", "-display", display, "-id", hex(window_id)])
    if "Map State: IsViewable" not in text:
        raise WindowDiscoveryError(f"Janela {hex(window_id)} não está visível.")
    return _check(
        WindowRegion(
            x=_field(text, "Absolute upper-left X"),
            y=_field(text, "Absolute upper-left Y"),
            width=_field(text, "Width"),
            height=_field(text, "Height"),
            display=display,
            window_id=window_id,
            window_name=name,
            source="window_id",
        )
    )


def resolve_region(
    *,
    explicit: WindowRegion | None = None,
    window_id: int | None = None,
    window_name: str | None = None,
    display: str | None = None,
    runner: Runner = _run,
) -> WindowRegion:
    """Precedência: região explícita, window_id, nome (exatamente uma janela correspondente)."""
    if explicit is not None:
        return _check(explicit)
    display = display or os.environ.get("DISPLAY") or ":0"
    if window_id is not None:
        return region_from_window_id(window_id, display=display, runner=runner)
    if not window_name:
        raise WindowDiscoveryError("Informe região, window_id ou nome da janela.")
    matches = []
    for line in runner(["xwininfo", "-display", display, "-root", "-tree"]).splitlines():
        found = _TREE_RE.match(line)
        if (
            found
            and window_name.casefold() in found.group(2).casefold()
            and int(found.group(3)) >= _MIN_SIZE
            and int(found.group(4)) >= _MIN_SIZE
        ):
            matches.append((int(found.group(1), 16), found.group(2)))
    if len(matches) != 1:
        raise WindowDiscoveryError(
            f"Esperada exatamente uma janela contendo {window_name!r}; encontradas: {matches}"
        )
    return region_from_window_id(matches[0][0], display=display, runner=runner, name=matches[0][1])
